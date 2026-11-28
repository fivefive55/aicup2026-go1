"""conf13（任務 13）：給 GPU 新成分用的公平版自測題庫——「格子題」。
新成分的輸出格式（npz）：
  question_ids、candidate_ids、S（真題 Q×C，越大越像）
  lno1（10, C, C）：每位候選人都拿掉第 j 盤（j = 候選人 CSV 裡的第幾盤，0 起算），第 i 位候選人那盤當 1 盤題，對每位候選人的分數 → lno1[j, i, c]
  lno2（5, C, C）：拿掉第 2m、2m+1 盤，第 i 位候選人那兩盤當 2 盤題 → lno2[m, i, c]
所以題目是固定的格子：1 盤題 10×C 題（編號 j·C＋i）、2 盤題 5×C 題（編號 10C＋m·C＋i）。
這裡替現有八個成分建同一批題目的公平版分數（每位候選人都拿掉同位置的盤），做法同 conf10／conf11：
  python conf13.py pub2|priv2|v3     → fable\\conf13\\grid_<池>.npz（hab 含 cbk、seq、res、ply、ph、rw、hd；每題 zrow）
  load_grid(name, mv)                → dict(Z 題×候選人×8、gold、ng、clean)
  emb_grid(name, mv)                 → 向量型成分（F10 同格式）在格子題上的公平版 cos（題×候選人，未 zrow）
核對：格子題裡跟 conf10／conf11 題庫同一題的（1 盤題、同一盤），hab、res 應該相同。"""
import importlib.util
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import conf8  # noqa: E402
import conf10  # noqa: E402
import conf11  # noqa: E402
from conf8 import LNO_SRC, W_CBK, hd_of  # noqa: E402
from flib2 import MODELS, V5  # noqa: E402
from flib3 import NV, OUT, nrm, zrow  # noqa: E402

CDIR = os.path.join(OUT, "conf13")
TAG = conf11.TAG


def grid(name):
    """回傳 cand、cids、gc（每盤屬於哪位候選人）、CI（候選人×10 的 CSV 列號，順序 = CSV 裡的第幾盤）、Qc、QH、Qn。"""
    from lno_tool import rebuild
    cand, cids, rows_of, gc, _, _, _ = rebuild(name)
    assert all(len(rows_of[c]) == 10 for c in cids)
    CI = np.stack([rows_of[c] for c in cids])
    C = len(cids)
    Qc, QH = [], []
    for j in range(10):
        for i in range(C):
            Qc.append(i)
            QH.append(CI[i, [j]])
    for m in range(5):
        for i in range(C):
            Qc.append(i)
            QH.append(CI[i, [2 * m, 2 * m + 1]])
    return cand, cids, gc, CI, np.array(Qc), QH, np.array([len(h) for h in QH])


def groups_of(C):
    """位置組合 → 題目編號（每組 C 題，第 i 題的正解是候選人 i）。"""
    g = {(j,): np.arange(j * C, (j + 1) * C) for j in range(10)}
    g.update({(2 * m, 2 * m + 1): np.arange(10 * C + m * C, 10 * C + (m + 1) * C) for m in range(5)})
    return g


def build_grid(name, pool):
    import hab6
    spec = importlib.util.spec_from_file_location("fair87", os.path.join(HERE, "87_fair_lno.py"))
    fair87 = importlib.util.module_from_spec(spec)
    sys.modules["fair87"] = fair87
    spec.loader.exec_module(fair87)
    hab6b = fair87.hab6b
    assert (hab6b.FIRST, hab6b.LOCAL, hab6.ALPHA["cbk2"]) == (80, 12, 1.0)
    cand, cids, gc, CI, Qc, QH, Qn = grid(name)
    C, Q, G = len(cids), len(Qc), len(cand)
    pos = np.zeros(G, np.int64)
    pos[CI] = np.arange(10)[None, :]
    groups = groups_of(C)
    sel = np.arange(Q)
    tag = LNO_SRC[name][2]
    # ---- 習慣（含 cbk）----
    d = pickle.load(open(os.path.join(OUT, "hab6", f"games_{name}.pkl"), "rb"))
    assert d["cand_owner"] == cand["player_id"].tolist()
    bgo = pickle.load(open(os.path.join(OUT, f"habit_bg_{tag}.pkl"), "rb"))
    bgc = pickle.load(open(os.path.join(OUT, "hab6", "bg_cbk.pkl"), "rb"))[tag]
    CG = pool.map(hab6b.job, list(zip(cand["sgf_content"], cand["color"])), chunksize=100)
    NF = hab6.H.NEW_FORMAT
    raw = sum(w * fair87.fair_scores(f, [g[0][f] for g in d["cand"]], [g[1][f] for g in d["cand"]], gc, pos, C, Qc, QH, sel, bgo, hab6.ALPHA[f]) for f, w in NF.items())
    cb = sum(fair87.fair_scores(f, [g[0][f] for g in CG], [g[1][f] for g in CG], gc, pos, C, Qc, QH, sel, bgc, hab6.ALPHA[f]) for f in ("cbk2", "cbk3"))
    comps = {"hab": zrow(raw + W_CBK * cb)}
    print(f"  [{name}] 習慣完成", flush=True)

    # ---- PLDA 類、SEQ、HD ----
    from lno_tool import make_funcs, rebuild
    _c, _cids, rows_of, _gc, _Qc, _QH, _Qn = rebuild(name)
    align, _, _ = make_funcs(cand, cids, rows_of, gc, _Qc, _QH)

    def fair_plda(model, X, ok=None):
        Y = model.transform(X)
        ok = np.ones(len(Y), bool) if ok is None else ok
        okf = ok.astype(float)
        Yo = Y * ok[:, None]
        sc, nc = Yo[CI].sum(1), okf[CI].sum(1)
        S = np.zeros((Q, C))
        for J, qs in groups.items():
            J = list(J)
            ncJ = nc - okf[CI[:, J]].sum(1)
            EJ = (sc - Yo[CI[:, J]].sum(1)) / np.maximum(ncJ, 1)[:, None]
            sq, nq = Yo[CI[:, J]].sum(1), okf[CI[:, J]].sum(1)          # 第 i 列 = 候選人 i 的題目
            s = model.score(EJ, ncJ, sq / np.maximum(nq, 1)[:, None], nq)
            s[:, ncJ == 0] = 0
            s[nq == 0] = 0
            S[qs] = s
        return S

    models = pickle.load(open(MODELS, "rb"))
    zk = np.load(os.path.join(NV, f"kata2_{TAG[name]}.npz"))
    ik = align(zk)
    zk_c = {k: zk[k][ik] for k in ("resid", "played", "cnt", "resid_w")}
    ph = {}
    for f in ("resid", "played"):
        comps["res" if f == "resid" else "ply"] = zrow(fair_plda(models[("all", f)], V5.vec(zk_c, f)))
        ph[f] = sum(zrow(fair_plda(models[(k, f)], V5.vec(zk_c, f, (k,)), zk_c["cnt"][:, k] > 0)) for k in range(3))
    comps["ph"] = zrow(ph["resid"]) + zrow(ph["played"])
    comps["rw"] = zrow(fair_plda(models[("rw",)], nrm(zk_c["resid_w"].astype(np.float32))))
    zs = np.load(os.path.join(NV, f"seq_{TAG[name]}.npz"))
    i_s = align(zs)
    comps["seq"] = zrow(_cos_grid(nrm(np.concatenate([nrm(zs[k][i_s].astype(np.float32)) for k in ("full", "crop", "open")], 1)).astype(np.float64), CI))
    hdg = cand["sgf_content"].map(hd_of).to_numpy().astype(float)
    ck, p0 = hdg[CI].sum(1), hdg.mean()
    HD = np.zeros((Q, C))
    for J, qs in groups.items():
        J = list(J)
        pp = (ck - hdg[CI[:, J]].sum(1) + p0 * 2) / (10 - len(J) + 2)
        k = hdg[CI[:, J]].sum(1)[:, None]
        HD[qs] = k * np.log(pp)[None, :] + (len(J) - k) * np.log(1 - pp)[None, :]
    comps["hd"] = zrow(HD)
    os.makedirs(CDIR, exist_ok=True)
    np.savez_compressed(os.path.join(CDIR, f"grid_{name}.npz"), **{k: v.astype(np.float32) for k, v in comps.items()})

    # ---- 核對：跟 conf10／conf11 題庫裡同一題（1 盤題）的分數 ----
    z10 = np.load(os.path.join(conf10.CDIR, f"lno_all_{name}.npz"))
    z11 = np.load(os.path.join(conf11.CDIR, f"fair_{name}.npz"))
    one = np.where(_Qn == 1)[0]
    gi = np.array([pos[_QH[q][0]] * C + _Qc[q] for q in one])
    print(f"  [{name}] 核對（{len(one)} 題 1 盤題）：格子題 vs 原題庫的最大差 hab {np.abs(comps['hab'][gi] - z10['hab'][one]).max():.1e}、"
          + "、".join(f"{k} {np.abs(comps[k][gi] - z11[k][one]).max():.1e}" for k in ("res", "ply", "ph", "rw", "seq", "hd")), flush=True)


def _cos_grid(E, CI):
    """向量型成分在格子題上的公平版 cos：題目向量的和 對 每位候選人拿掉同位置後的和。"""
    C = len(CI)
    EC = E[CI]
    SC = EC.sum(1)
    S = np.zeros((15 * C, C))
    for J, qs in groups_of(C).items():
        J = list(J)
        S[qs] = nrm(EC[:, J].sum(1)) @ nrm(SC - EC[:, J].sum(1)).T
    return S


def emb_grid(name, mv):
    from lno_tool import make_funcs, rebuild
    cand, cids, rows_of, gc, Qc, QH, Qn = rebuild(name)
    align, _, _ = make_funcs(cand, cids, rows_of, gc, Qc, QH)
    zz = np.load(os.path.join(NV, f"{mv}_{TAG[name]}.npz"))
    E = nrm(zz["emb"][align(zz)].astype(np.float32)).astype(np.float64)
    return _cos_grid(E, np.stack([rows_of[c] for c in cids]))


def load_grid(name, mv="mvF10"):
    z = np.load(os.path.join(CDIR, f"grid_{name}.npz"))
    C = z["hab"].shape[1]
    mvz = zrow(emb_grid(name, mv))
    Z = np.stack([z["hab"], z["seq"], z["res"], z["ply"], z["ph"], z["rw"], mvz, z["hd"]], -1).astype(np.float64)
    gold = np.concatenate([np.tile(np.arange(C), 10), np.tile(np.arange(C), 5)])
    ng = np.concatenate([np.ones(10 * C, int), np.full(5 * C, 2)])
    tw = np.load(os.path.join(OUT, "61_twins.npz"))
    clean = (tw[f"S_{name}"].max(1) < -20)[gold]
    return dict(Z=Z, gold=gold, ng=ng, clean=clean, name=name, C=C)


if __name__ == "__main__":
    import time
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(10) as pool:
        for n in (sys.argv[1:] or ["pub2", "priv2", "v3"]):
            build_grid(n, pool)
            print(f"[{n}] 完成，{time.time() - t0:.0f} 秒", flush=True)
