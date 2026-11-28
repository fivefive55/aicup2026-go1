"""fusion 第二輪共用（2026/11/15）：v5d 基準（tools\\score_v5.py，PLDA 5,416 人）＋ v3 池的逐手特徵。
只讀既有檔案；快取寫到 %AICUP_DATA%\\fable\\v5d_parts.npz、v5d_models.pkl。只用折 0–2。"""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from flib import B, OUT, DEV, PLDA, Pool, alone, dev_mask, fixed, index, lofo_add, nrm, official, zrow  # noqa: E402,F401
import score_v5 as V5  # noqa: E402  （唯讀匯入 tools\score_v5.py）

NV = os.path.join(B, "nv15")
TRAIN = [os.path.join(NV, f) for f in ("kata_trainbg.npz", "kata2_trainbg2.npz", "kata2_trainbg3.npz", "kata2_trainbg4.npz")]
W5 = {"hab": 1.0, "seq": 2.0, "res": 3.0, "ply": 3.0, "ph": 1.0, "rw": 1.0}
PARTS, MODELS = os.path.join(OUT, "v5d_parts.npz"), os.path.join(OUT, "v5d_models.pkl")


def load_v5d():
    """回傳 (pool, parts, base, models, kc, kq, zk)。
    parts：v5d 的六個 zrow 過的成分＋未正規化的 LLR（raw_*）；models：{('all','resid'):PLDA, (0,'resid'):…, ('rw',):…}。"""
    p = Pool("v3_8001")
    zk = np.load(os.path.join(NV, "kata2_v3.npz"))
    kc, kq = index(zk, p.qids, p.cids)
    if os.path.exists(PARTS) and os.path.exists(MODELS):
        z = np.load(PARTS)
        parts = {k: z[k] for k in z.files}
        models = pickle.load(open(MODELS, "rb"))
    else:
        ex = set(open(os.path.join(B, "bench", "v3_8001", "holdout_players.txt"), encoding="utf-8").read().split())
        tr, tw = V5.load_train(TRAIN, ex)
        print(f"PLDA 訓練：全盤／分段 {len(set(tr['owner'])):,} 人；加權殘差 {len(set(tw['owner'])):,} 人", flush=True)
        models = {}
        c = V5.components(zk, tr, tw, kc, kq, models)
        zs = np.load(os.path.join(NV, "seq_v3.npz"))
        cat = nrm(np.concatenate([nrm(zs[k].astype(np.float32)) for k in ("full", "crop", "open")], 1))
        sc, sq = index(zs, p.qids, p.cids)
        seq = nrm(np.stack([cat[i].mean(0) for i in sq])) @ nrm(np.stack([cat[i].mean(0) for i in sc])).T
        h = p.load_scores(os.path.join(B, "v2run", "habitnew2_v3_8001", "scores_val.npz"))
        parts = {"hab": zrow(h), "seq": zrow(seq), "res": zrow(c["resid"]), "ply": zrow(c["played"]),
                 "ph": zrow(c["resid_ph"]) + zrow(c["played_ph"]), "rw": zrow(c["resid_w"]),
                 "raw_res": c["resid"], "raw_ply": c["played"], "raw_rw": c["resid_w"],
                 "res_ph": c["resid_ph"], "ply_ph": c["played_ph"]}
        np.savez_compressed(PARTS, **parts)
        pickle.dump(models, open(MODELS, "wb"))
    base = sum(w * parts[k] for k, w in W5.items())
    return p, parts, base, models, kc, kq, zk


def fuse5(parts, **repl):
    """v5 合併；repl 可以換掉某個成分（給未正規化的分數矩陣，這裡會 zrow）。ph 要給 (resid 段和, played 段和)。"""
    P = dict(parts)
    for k, v in repl.items():
        P[k] = (zrow(v[0]) + zrow(v[1])) if k == "ph" else zrow(v)
    return sum(w * P[k] for k, w in W5.items())


class Moves:
    """v3 池的逐手特徵（kata_dump3）：每手 384 維的 resid／played（fp16，記憶體映射）＋純量。"""

    def __init__(self):
        z = np.load(os.path.join(NV, "k3_v3.npz"))
        self.z = z
        self.game = z["mv_game"].astype(np.int64)
        self.no = z["mv_no"].astype(np.int64)
        self.logp = z["mv_logp"].astype(np.float32)
        self.ent = z["mv_ent"].astype(np.float32)
        self.rank = z["mv_rank"].astype(np.int64)
        self.top = z["mv_top"].astype(np.float32)
        self.col = z["mv_col"].astype(np.int64)
        self.G = len(z["owner"])
        self.M = len(self.game)
        self._arr = {}
        self.phase = np.searchsorted(np.array([40, 120]), self.no, side="left").clip(0, 2)

    def arr(self, key):
        """key = resid / played；第一次用到才開檔（記憶體映射）。"""
        if key not in self._arr:
            a = np.load(os.path.join(NV, "k3_v3_mvres.npy" if key == "resid" else "k3_v3_mvply.npy"), mmap_mode="r")
            assert a.shape == (self.M, 384), (a.shape, self.M)
            self._arr[key] = a
        return self._arr[key]

    @property
    def res(self):
        return self.arr("resid")

    @property
    def ply(self):
        return self.arr("played")

    def pool(self, key, w=None, mask=None, unit=False, chunk=100000):
        """每盤的（加權）平均向量 (G,384) float64 與權重總和 (G,)。w：每手權重；mask：只用哪些手；unit：每手先正規化成單位長度。"""
        X = self.arr(key)
        out = np.zeros((self.G, 384))
        tot = np.zeros(self.G)
        ww = np.ones(self.M, np.float64) if w is None else np.asarray(w, np.float64)
        if mask is not None:
            ww = ww * mask
        for s in range(0, self.M, chunk):
            e = min(s + chunk, self.M)
            x = np.asarray(X[s:e], np.float32)
            if unit:
                x = nrm(x)
            wc = ww[s:e]
            np.add.at(out, self.game[s:e], x * wc[:, None])
            np.add.at(tot, self.game[s:e], wc)
        return out / np.maximum(tot, 1e-9)[:, None], tot


def llr(model, X, kc, kq, ok=None):
    """X：每盤向量（未正規化也可以，這裡會 nrm）；ok：哪些盤有效（沒有手的盤不算進平均）。"""
    Y = model.transform(nrm(X.astype(np.float32)))
    if ok is None:
        return V5.llr(model, Y, kc, kq)
    ci = [i[ok[i]] for i in kc]
    qi = [i[ok[i]] for i in kq]
    k = Y.shape[1]
    E = np.stack([Y[i].mean(0) if len(i) else np.zeros(k) for i in ci])
    T = np.stack([Y[i].mean(0) if len(i) else np.zeros(k) for i in qi])
    ne = np.array([len(i) for i in ci])
    nt = np.array([len(i) for i in qi])
    S = np.concatenate([model.score(E, ne, T[s:s + 100], nt[s:s + 100]) for s in range(0, len(T), 100)])
    S[nt == 0, :] = 0
    S[:, ne == 0] = 0
    return S
