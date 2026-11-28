"""新增測試集（候選 10 盤、每題 1–5 盤、黑白混）的第三版合併（2026/11/13）：
  S = zrow(習慣 new) + w_seq·zrow(SEQ 串接) + w_res·zrow(KataGo 決策殘差 判別) + w_ply·zrow(KataGo 落點特徵 判別)
- 習慣 new：tools/habits.py --features new（重挑權重 + 角部對齊開局 copen）
- SEQ 串接：每盤 full / 32 手片段平均 / 開局段 三個向量各自正規化後串接；候選人、題目各取平均，cosine
- KataGo：b18c384nbt-humanv0（段位未知的中繼資料）每手前向；每盤目標玩家的
  resid = 實際落點 trunk − 策略加權期望 trunk、played = 實際落點 trunk（依手數段平均後再全盤加權平均，正規化）
  判別：用「這個候選池自己的 6,000 盤（有候選人標籤）」估同人內共變異數（收縮 α=0.3），高斯線性判別打分
  （只用候選資料、不用題目答案，正式新題照做即可）
權重在 v3 評估池（598 候選、1,200 題、按玩家 4 折）開發折 0–2 上挑：舊做法 0.4506 → 0.6567（三折 +0.18～+0.24）

    python tools/score_v3.py --habit DIR --seq seq.npz --kata kata.npz --tests DIR --splits 2_public 2_private --out DIR
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from habits import split_file  # noqa: E402

W_SEQ, W_RES, W_PLY = 2.5, 2.0, 1.5
LDA_ALPHA = 0.3


def zrow(M):
    return (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-12)


def nrm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def gauss_lda(X, c_idx, q_idx, alpha=LDA_ALPHA):
    m = np.stack([X[i].mean(0) for i in c_idx])
    R = np.concatenate([X[i] - m[j] for j, i in enumerate(c_idx)])
    Sw = R.T @ R / len(R)
    D = Sw.shape[0]
    Sw = (1 - alpha) * Sw + alpha * np.trace(Sw) / D * np.eye(D)
    W = np.linalg.inv(Sw)
    Q = np.stack([X[i].mean(0) for i in q_idx])
    return Q @ W @ m.T - 0.5 * np.einsum("jd,de,je->j", m, W, m)[None, :]


def index(z, qids, cids):
    own, kind = z["owner"], z["kind"]
    by = {}
    for i, (o, k) in enumerate(zip(own, kind)):
        by.setdefault((str(o), str(k)), []).append(i)
    c_idx = [np.array(by[(c, "cand")]) for c in cids]
    q_idx = [np.array(by[(q, "query")]) for q in qids]
    return c_idx, q_idx


def kata_vec(z, key):
    X = z[key].astype(np.float32)
    w = z["cnt"].astype(np.float32)[..., None]
    return nrm((X * w).sum(1) / np.maximum(w.sum(1), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--habit", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--kata", required=True)
    ap.add_argument("--tests", required=True)
    ap.add_argument("--splits", nargs="+", default=["2_public", "2_private"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    zs, zk = np.load(args.seq), np.load(args.kata)
    cat = nrm(np.concatenate([nrm(zs[k].astype(np.float32)) for k in ("full", "crop", "open")], 1))
    res, ply = kata_vec(zk, "resid"), kata_vec(zk, "played")
    os.makedirs(args.out, exist_ok=True)
    for sp in args.splits:
        h = np.load(os.path.join(args.habit, f"scores_{sp}.npz"), allow_pickle=False)
        qids, cids = [str(x) for x in h["question_ids"]], [str(x) for x in h["candidate_ids"]]
        test = pd.read_csv(split_file(args.tests, "test", sp), dtype=str, usecols=["question_id"])
        assert set(test["question_id"]) == set(qids)
        sc, sq = index(zs, qids, cids)
        kc, kq = index(zk, qids, cids)
        seq = nrm(np.stack([cat[i].mean(0) for i in sq])) @ nrm(np.stack([cat[i].mean(0) for i in sc])).T
        S = (zrow(h["scores"].astype(float)) + W_SEQ * zrow(seq)
             + W_RES * zrow(gauss_lda(res, kc, kq)) + W_PLY * zrow(gauss_lda(ply, kc, kq)))
        np.savez(os.path.join(args.out, f"scores_{sp}.npz"), scores=S, question_ids=np.array(qids), candidate_ids=np.array(cids))
        print(f"{sp}：{len(qids)} 題 × {len(cids)} 位候選人", flush=True)


if __name__ == "__main__":
    main()
