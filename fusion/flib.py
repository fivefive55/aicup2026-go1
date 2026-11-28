"""fusion 共用：載入 v3 評估池、目前合併（score_v4）的四個成分、PLDA 打分、輪流挑權重。
只讀既有檔案；輸出一律寫到 %AICUP_DATA%\\fable。只用折 0–2（第 3 折鎖定，不報）。"""
import os
import sys

import numpy as np

B = os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go")
OUT = os.path.join(B, "fable")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(B, "scripts"))  # 後備：找不到套件內的 scripts_v3 才用資料根目錄的 scripts
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts_v3"))  # 優先：程式包自己的 v3lib
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
from v3lib import Pool, nrm, official, zrow  # noqa: E402,F401
from plda import PLDA  # noqa: E402,F401

DEV = (0, 1, 2)
W4 = {"hab": 1.0, "seq": 2.0, "res256": 3.0, "ply256": 3.0}


def load_base():
    """回傳 (pool, C, base)：C 是 score_v4 的四個 zrow 過的成分，base 是目前的合併分數（開發 0.7006）。"""
    p = Pool("v3_8001")
    z = np.load(os.path.join(B, "v2run", "kata_plda_v3.npz"))
    C = {k: z[k].astype(np.float64) for k in W4}
    base = sum(w * C[k] for k, w in W4.items())
    return p, C, base


def index(z, qids, cids):
    own, kind = z["owner"], z["kind"]
    by = {}
    for i, (o, k) in enumerate(zip(own, kind)):
        by.setdefault((str(o), str(k)), []).append(i)
    return [np.array(by[(c, "cand")]) for c in cids], [np.array(by[(q, "query")]) for q in qids]


def kata_vec(z, key, phases=None):
    """每盤向量：三段依手數加權平均（= 全盤逐手平均）後正規化；phases 指定只用哪幾段。"""
    X = z[key].astype(np.float32)
    w = z["cnt"].astype(np.float32)[..., None]
    if phases is not None:
        X, w = X[:, phases], w[:, phases]
    return nrm((X * w).sum(1) / np.maximum(w.sum(1), 1))


def plda_score(model, Y, c_idx, q_idx, wts=None):
    """Y：投影後的每盤向量；候選、題目各取（加權）平均後用集合似然比打分。"""
    def mean(i):
        if wts is None:
            return Y[i].mean(0)
        w = wts[i][:, None]
        return (Y[i] * w).sum(0) / w.sum()
    E = np.stack([mean(i) for i in c_idx])
    T = np.stack([mean(i) for i in q_idx])
    ne = np.array([len(i) for i in c_idx])
    nt = np.array([len(i) for i in q_idx])
    return np.concatenate([model.score(E, ne, T[s:s + 100], nt[s:s + 100]) for s in range(0, len(T), 100)])


def dev_mask(p):
    return np.isin(p.fold, DEV)


def lofo_add(p, base, new, grid=(0, 0.25, 0.5, 1, 1.5, 2, 3, 4), name="", quiet=False):
    """base + w·new：兩折挑 w、第三折測（輪流）。new 可以是一個矩陣或 {名稱: 矩陣}（多個時各自一個權重，格點搜尋）。
    回傳 (輪流測的逐題分數, 開發折全體挑的權重)。"""
    import itertools
    if not isinstance(new, dict):
        new = {"x": new}
    keys = list(new)
    b = official(base, p.gold)
    allsc = {ws: official(base + sum(w * new[k] for w, k in zip(ws, keys)), p.gold) for ws in itertools.product(grid, repeat=len(keys))}
    dev = dev_mask(p)
    out = np.zeros(len(p.gold))
    picks = []
    for t in DEV:
        tr = np.isin(p.fold, [f for f in DEV if f != t])
        best = max(allsc, key=lambda w: allsc[w][tr].mean())
        picks.append(best)
        out[p.fold == t] = allsc[best][p.fold == t]
    best_all = max(allsc, key=lambda w: allsc[w][dev].mean())
    d = out - b
    if not quiet:
        print(f"{name:<36} 輪流測 {out[dev].mean():.4f}（基準 {b[dev].mean():.4f}）Δ {d[dev].mean():+.4f}  各折 "
              + " ".join(f"{d[p.fold == f].mean():+.3f}" for f in DEV)
              + "  | " + " ".join(f"{n}盤 {d[dev & (p.ng == n)].mean():+.3f}" for n in (1, 2, 3, 5))
              + f"  | 各折挑的 w {picks}，全開發 {best_all} → {allsc[best_all][dev].mean():.4f}", flush=True)
    return out, best_all


def fixed(p, base, S, name=""):
    """不挑任何參數的直接比較：S 對 base 的逐折增益。"""
    b, s = official(base, p.gold), official(S, p.gold)
    dev = dev_mask(p)
    d = s - b
    print(f"{name:<36} 開發 {s[dev].mean():.4f}（基準 {b[dev].mean():.4f}）Δ {d[dev].mean():+.4f}  各折 "
          + " ".join(f"{d[p.fold == f].mean():+.3f}" for f in DEV)
          + "  | " + " ".join(f"{n}盤 {s[dev & (p.ng == n)].mean():.3f}" for n in (1, 2, 3, 5)), flush=True)
    return s


def alone(p, S, name=""):
    s = official(S, p.gold)
    dev = dev_mask(p)
    print(f"{name:<36} 單獨 {s[dev].mean():.4f}  各折 " + " ".join(f"{s[p.fold == f].mean():.3f}" for f in DEV)
          + "  | " + " ".join(f"{n}盤 {s[dev & (p.ng == n)].mean():.3f}" for n in (1, 2, 3, 5)), flush=True)
    return s
