"""conf10（任務 10）：公平版留 n 盤自測擴到全部盤數（1／2／3／5 盤題），給「模擬出題結構＋結構重排」用。
跟 conf8.build_lno 的差別：sel = 全部題目；mv 成分也用公平版（每位候選人都拿掉題目用掉的那幾個位置的盤）。
  build_all(name, pool)   → fable\\conf10\\lno_all_<池>.npz（習慣含 cbk 的公平版、HD、其餘成分沿用 fable\\lno\\）
  load_all(name, mv)      → dict(Z 題×候選人×8、gold、ng、clean)
注意：seq／res／ply／ph／rw 沿用 30_lno_make 的版本（只有正解候選人扣掉題目盤）。"""
import importlib.util
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import conf8  # noqa: E402
from conf8 import LNO_SRC, W_CBK, hd_of  # noqa: E402
from flib3 import NV, OUT, load_lno as _load_lno, nrm, zrow  # noqa: E402

CDIR = os.path.join(OUT, "conf10")


def build_all(name, pool):
    import hab6
    from lno_tool import rebuild
    spec = importlib.util.spec_from_file_location("fair87", os.path.join(HERE, "87_fair_lno.py"))
    fair87 = importlib.util.module_from_spec(spec)
    sys.modules["fair87"] = fair87
    spec.loader.exec_module(fair87)
    hab6b = fair87.hab6b
    assert (hab6b.FIRST, hab6b.LOCAL, hab6.ALPHA["cbk2"]) == (80, 12, 1.0)
    NF = hab6.H.NEW_FORMAT
    L = _load_lno(name)
    cand, cids, rows_of, gc, Qc, QH, Qn = rebuild(name)
    assert np.array_equal(Qc, L["gold"]) and np.array_equal(Qn, L["ng"])
    tag = LNO_SRC[name][2]
    pos = np.zeros(len(cand), np.int64)
    for c in cids:
        pos[rows_of[c]] = np.arange(len(rows_of[c]))
    sel = np.arange(len(Qn))
    d = pickle.load(open(os.path.join(OUT, "hab6", f"games_{name}.pkl"), "rb"))
    assert d["cand_owner"] == cand["player_id"].tolist()
    bgo = pickle.load(open(os.path.join(OUT, f"habit_bg_{tag}.pkl"), "rb"))
    bgc = pickle.load(open(os.path.join(OUT, "hab6", "bg_cbk.pkl"), "rb"))[tag]
    CG = pool.map(hab6b.job, list(zip(cand["sgf_content"], cand["color"])), chunksize=100)
    raw = sum(w * fair87.fair_scores(f, [g[0][f] for g in d["cand"]], [g[1][f] for g in d["cand"]], gc, pos, len(cids), Qc, QH, sel, bgo, hab6.ALPHA[f]) for f, w in NF.items())
    cb = sum(fair87.fair_scores(f, [g[0][f] for g in CG], [g[1][f] for g in CG], gc, pos, len(cids), Qc, QH, sel, bgc, hab6.ALPHA[f]) for f in ("cbk2", "cbk3"))
    hdg = cand["sgf_content"].map(hd_of).to_numpy()
    ck, cn = np.bincount(gc, hdg, len(cids)), np.bincount(gc, minlength=len(cids)).astype(float)
    p0 = hdg.mean()
    HD = np.zeros((len(sel), len(cids)))
    for a, q in enumerate(sel):
        h = QH[q]
        k, n = ck.copy(), cn.copy()
        k[Qc[q]] -= hdg[h].sum()
        n[Qc[q]] -= len(h)
        pp = (k + p0 * 2) / (n + 2)
        HD[a] = hdg[h].sum() * np.log(pp) + (len(h) - hdg[h].sum()) * np.log(1 - pp)
    tw = np.load(os.path.join(OUT, "61_twins.npz"))
    clean = tw[f"S_{name}"].max(1)[Qc] < -20
    os.makedirs(CDIR, exist_ok=True)
    np.savez_compressed(os.path.join(CDIR, f"lno_all_{name}.npz"), gold=Qc, ng=Qn, clean=clean,
                        hab=zrow(raw + W_CBK * cb).astype(np.float32), hd=zrow(HD).astype(np.float32),
                        **{k: L[k].astype(np.float32) for k in ("seq", "res", "ply", "ph", "rw")})


def fair_mv(name, mv):
    """公平版池化分數：題目平均向量 vs 每位候選人「拿掉題目用掉的位置」之後的平均向量。全部題目。"""
    from lno_tool import make_funcs, rebuild
    cand, cids, rows_of, gc, Qc, QH, Qn = rebuild(name)
    align, sums, cos_lno = make_funcs(cand, cids, rows_of, gc, Qc, QH)
    zz = np.load(os.path.join(NV, f"{mv}_{LNO_SRC[name][1]}.npz"))
    E = nrm(zz["emb"][align(zz)].astype(np.float32)).astype(np.float64)
    assert all(len(rows_of[c]) == 10 for c in cids)
    CI = np.stack([rows_of[c] for c in cids])
    pos = np.zeros(len(cand), np.int64)
    for c in cids:
        pos[rows_of[c]] = np.arange(10)
    EC = E[CI]                                         # 候選人×10×維度
    SC = EC.sum(1)
    S = np.zeros((len(Qc), len(cids)))
    for q, h in enumerate(QH):
        S[q] = nrm(E[h].sum(0)[None])[0] @ nrm(SC - EC[:, pos[h]].sum(1)).T
    return S


def load_all(name, mv="mvF10"):
    z = np.load(os.path.join(CDIR, f"lno_all_{name}.npz"))
    mvz = zrow(fair_mv(name, mv))
    Z = np.stack([z["hab"], z["seq"], z["res"], z["ply"], z["ph"], z["rw"], mvz, z["hd"]], -1).astype(np.float64)
    return dict(Z=Z, gold=z["gold"], ng=z["ng"], clean=z["clean"], name=name)
