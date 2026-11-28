"""conf11（11/19）：把題庫的八個成分全部做成「公平版」。
conf10 的題庫裡只有 hab 與 mv 是公平版（每位候選人都拿掉題目用掉的那幾個位置的盤）；res／ply／ph／rw／seq／hd 沿用 30_lno_make 的做法，
只有正解候選人少了參考盤（其他人仍是 10 盤）。正式題每個人都有 10 盤，所以那樣可能偏袒 F10。這裡把六個舊成分也改成公平版：
  一題留出正解候選人第 J 組位置的盤 → 所有候選人都拿掉自己第 J 組位置的盤，再用同一個 PLDA／cosine 公式計分。
  build_fair(name)     → fable\\conf11\\fair_<池>.npz（seq、res、ply、ph、rw、hd；都每題 zrow）
  load_fair(name, mv)  → dict(Z 題×候選人×8、gold、ng、clean)；hab 用 conf10 的快取、mv 用 conf10.fair_mv
核對：公平版裡「正解那一格」跟舊版相同（同樣的盤被拿掉），所以把舊版的整列算出來、換上公平版的正解格，應該等於 fable\\lno\\ 存的值。"""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import conf10  # noqa: E402
from conf8 import hd_of  # noqa: E402
from flib2 import MODELS, NV, OUT, V5, nrm, zrow  # noqa: E402
from flib3 import load_lno as _load_lno  # noqa: E402

CDIR = os.path.join(OUT, "conf11")
TAG = {"pub2": "test2", "priv2": "test2", "v3": "v3"}


def build_fair(name):
    from lno_tool import make_funcs, rebuild
    cand, cids, rows_of, gc, Qc, QH, Qn = rebuild(name)
    align, _, _ = make_funcs(cand, cids, rows_of, gc, Qc, QH)
    C, Q, G = len(cids), len(Qc), len(cand)
    assert all(len(rows_of[c]) == 10 for c in cids)
    pos = np.zeros(G, np.int64)
    for c in cids:
        pos[rows_of[c]] = np.arange(10)
    row_of = np.zeros((C, 10), np.int64)
    row_of[gc, pos] = np.arange(G)
    groups = {}
    for q in range(Q):
        groups.setdefault(tuple(sorted(pos[QH[q]])), []).append(q)
    print(f"[{name}] 題目 {Q}，位置組合 {len(groups)} 種", flush=True)
    old = _load_lno(name)

    def cand_sums(Y, ok):
        Yo = Y * ok[:, None]
        sc = np.zeros((C, Y.shape[1]))
        np.add.at(sc, gc, Yo)
        return Yo, sc, np.bincount(gc, weights=ok.astype(float), minlength=C)

    def fair_plda(model, X, ok=None, check=None):
        Y = model.transform(X)
        ok = np.ones(len(Y), bool) if ok is None else ok
        okf = ok.astype(float)
        Yo, sc, nc = cand_sums(Y, ok)
        S = np.zeros((Q, C))
        for J, qs in groups.items():
            qs = np.array(qs)
            ncJ = nc - sum(okf[row_of[:, j]] for j in J)
            EJ = (sc - sum(Yo[row_of[:, j]] for j in J)) / np.maximum(ncJ, 1)[:, None]
            sq = np.stack([Yo[QH[q]].sum(0) for q in qs])
            nq = np.array([okf[QH[q]].sum() for q in qs])
            s = model.score(EJ, ncJ, sq / np.maximum(nq, 1)[:, None], nq)
            s[:, ncJ == 0] = 0
            s[nq == 0] = 0
            S[qs] = s
        if check is not None:                          # 舊版的整列（其他人用 10 盤）＋公平版的正解格 → 應等於存檔
            E = sc / np.maximum(nc, 1)[:, None]
            err = 0.0
            for q in (0, Q // 2, Q - 1):
                sq = Yo[QH[q]].sum(0)[None]
                nq = np.array([okf[QH[q]].sum()])
                r = model.score(E, nc, sq / np.maximum(nq, 1)[:, None], nq)[0]
                r[nc == 0] = 0
                r[Qc[q]] = S[q, Qc[q]]
                err = max(err, float(np.abs(zrow(r[None])[0] - old[check][q]).max()))
            print(f"    核對 {check}：公平版的正解格放回舊版整列後，跟存檔最大差 {err:.1e}", flush=True)
        return S

    def fair_cos(V):
        sc = np.zeros((C, V.shape[1]))
        np.add.at(sc, gc, V)
        S = np.zeros((Q, C))
        for J, qs in groups.items():
            cen = nrm(sc - sum(V[row_of[:, j]] for j in J))
            for q in qs:
                S[q] = nrm(V[QH[q]].sum(0)[None])[0] @ cen.T
        return S

    models = pickle.load(open(MODELS, "rb"))
    zk = np.load(os.path.join(NV, f"kata2_{TAG[name]}.npz"))
    ik = align(zk)
    zk_c = {k: zk[k][ik] for k in ("resid", "played", "cnt", "resid_w")}
    comps, ph = {}, {}
    for f in ("resid", "played"):
        k8 = "res" if f == "resid" else "ply"
        comps[k8] = zrow(fair_plda(models[("all", f)], V5.vec(zk_c, f), check=k8))
        ph[f] = sum(zrow(fair_plda(models[(k, f)], V5.vec(zk_c, f, (k,)), zk_c["cnt"][:, k] > 0)) for k in range(3))
    comps["ph"] = zrow(ph["resid"]) + zrow(ph["played"])
    comps["rw"] = zrow(fair_plda(models[("rw",)], nrm(zk_c["resid_w"].astype(np.float32)), check="rw"))
    zs = np.load(os.path.join(NV, f"seq_{TAG[name]}.npz"))
    i_s = align(zs)
    comps["seq"] = zrow(fair_cos(nrm(np.concatenate([nrm(zs[k][i_s].astype(np.float32)) for k in ("full", "crop", "open")], 1)).astype(np.float64)))
    hdg = cand["sgf_content"].map(hd_of).to_numpy()
    ck, cn = np.bincount(gc, hdg, C), np.bincount(gc, minlength=C).astype(float)
    p0 = hdg.mean()
    HD = np.zeros((Q, C))
    for J, qs in groups.items():
        pp = (ck - sum(hdg[row_of[:, j]] for j in J) + p0 * 2) / (cn - len(J) + 2)
        for q in qs:
            h = QH[q]
            HD[q] = hdg[h].sum() * np.log(pp) + (len(h) - hdg[h].sum()) * np.log(1 - pp)
    comps["hd"] = zrow(HD)
    os.makedirs(CDIR, exist_ok=True)
    np.savez_compressed(os.path.join(CDIR, f"fair_{name}.npz"), **{k: v.astype(np.float32) for k, v in comps.items()})
    from flib import official
    for k in ("seq", "res", "ply", "ph", "rw"):
        a, b = official(comps[k], Qc), official(old[k].astype(np.float64), Qc)
        print(f"    {k:<4} 單獨（1／2／3／5 盤）公平版 " + "／".join(f"{a[Qn == n].mean():.3f}" for n in (1, 2, 3, 5)) + "｜舊版 " + "／".join(f"{b[Qn == n].mean():.3f}" for n in (1, 2, 3, 5)), flush=True)


def load_fair(name, mv="mvF10"):
    z = np.load(os.path.join(conf10.CDIR, f"lno_all_{name}.npz"))
    f = np.load(os.path.join(CDIR, f"fair_{name}.npz"))
    mvz = zrow(conf10.fair_mv(name, mv))
    Z = np.stack([z["hab"], f["seq"], f["res"], f["ply"], f["ph"], f["rw"], mvz, f["hd"]], -1).astype(np.float64)
    return dict(Z=Z, gold=z["gold"], ng=z["ng"], clean=z["clean"], name=name)


if __name__ == "__main__":
    for n in (sys.argv[1:] or ["pub2", "priv2", "v3"]):
        build_fair(n)
