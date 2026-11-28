"""fusion 第三輪共用（2026/11/16）：v7 基準（tools\\score_v7.py：v5d 各成分 + 可學習池化 D）。只用折 0–2。"""
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from flib import B, OUT, DEV, Pool, alone, dev_mask, fixed, index, lofo_add, nrm, official, zrow  # noqa: E402,F401

NV = os.path.join(B, "nv15")
KEYS = ("hab", "seq", "res", "ply", "ph", "rw", "mv")
W7 = {"hab": 1.0, "seq": 0.5, "res": 2.0, "ply": 2.0, "ph": 1.0, "rw": 1.0, "mv": 4.0}


def mv_cos(z, qids, cids, w=None):
    """w：每盤權重（11/18 實驗 91 的手數^a 加權）；None = 等權（原本的做法）。"""
    E = nrm(z["emb"].astype(np.float32))
    if w is not None:
        E = E * w.astype(np.float32)[:, None]
    c_idx, q_idx = index(z, qids, cids)
    return nrm(np.stack([E[i].mean(0) for i in q_idx])) @ nrm(np.stack([E[i].mean(0) for i in c_idx])).T


def move_w(z, split, a):
    """split = v3／test2：從同順序的 kata2 檔取手數，回傳 手數^a（a = 0 回傳 None）。"""
    if not a:
        return None
    k = np.load(os.path.join(NV, f"kata2_{split}.npz"))
    assert (k["owner"] == z["owner"]).all() and (k["kind"] == z["kind"]).all()
    return k["cnt"].sum(1).astype(np.float64) ** a


def load_v7(extra_mv=()):
    """回傳 (pool, C, base)：C = 七個 zrow 過的成分（Pool 的題目／候選人順序），base = v7 合併（開發 0.7803）。"""
    p = Pool("v3_8001")
    d = os.path.join(B, "v2run", "v5d_v3_8001")
    h = np.load(os.path.join(d, "scores_val.npz"))
    nq, nc = [str(x) for x in h["question_ids"]], [str(x) for x in h["candidate_ids"]]
    ix = np.ix_([nq.index(q) for q in p.qids], [nc.index(c) for c in p.cids])
    z = np.load(os.path.join(d, "parts_val.npz"))
    C = {k: z[k][ix].astype(np.float64) for k in z.files}
    C["mv"] = zrow(mv_cos(np.load(os.path.join(NV, "mvD_v3.npz")), p.qids, p.cids)).astype(np.float64)
    for m in extra_mv:
        C[m] = zrow(mv_cos(np.load(os.path.join(NV, f"{m}_v3.npz")), p.qids, p.cids)).astype(np.float64)
    base = sum(w * C[k] for k, w in W7.items())
    return p, C, base


def load_lno(name):
    """留 n 盤自測（30_lno_make.py）：回傳 dict（gold、ng、grp、七個成分）。"""
    z = np.load(os.path.join(OUT, "lno", f"{name}.npz"))
    return {k: z[k] for k in z.files}


def mixscore(s, ng):
    """跟正式一樣的組成：1/2/3/5 盤題各四分之一。"""
    return float(np.mean([s[ng == n].mean() for n in (1, 2, 3, 5)]))


def mixw(ng):
    w = np.zeros(len(ng))
    for n in (1, 2, 3, 5):
        w[ng == n] = 0.25 / (ng == n).sum()
    return w
