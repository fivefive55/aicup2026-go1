"""出題結構重排第二版（2026/11/16；tools\\rerank_structure.py 的複製＋修改，原檔沒有動）。
跟第一版的差別只在 1 盤題：
  第一版：1 盤題自己一組做欄上限 1 的 Sinkhorn。
  第二版：1 盤題不做上限（--cap1 可以加回來），改加「正解不是 3 盤題玩家」的先驗：
          分數 += log(1 − (1−ρ)·m3(c)) / τ1，m3(c) = 2／3／5 盤題重排後，候選人 c 被某一題 3 盤題認領的機率。
依據：正式 public、private 的 1 盤題，正解來自 3 盤題玩家的比例估計值都是 0（隨機抽應為 0.17，
  自測模擬裡隨機抽時估計值 < 0.02 的機率是 0.013）。1 盤題彼此有沒有重複的人，資料分不出來，所以預設不做上限。
自測模擬（65_no3_prior.log，對第一版的配對差）：ρ=0.3 不做上限，結構成立時 +0.001～0.007，結構不成立時 −0.001～−0.004。
τ1 是 1 盤題分數的校正溫度（v7 的分數在 v3 開發折學到 0.38；合併方式或權重改了要重學，做法見 40_structure_test.py）。
2／3／5 盤題的結果跟第一版完全相同。

    python rerank_structure_v2.py --scores DIR --tests DIR --splits 2_public 2_private --out DIR [--rho 0.3] [--tau1 0.38] [--cap1]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
from habits import split_file  # noqa: E402

TEMP = 0.06


def cap_sinkhorn(S, temp=TEMP, iters=100):
    L = (S - S.mean()) / (S.std() + 1e-12) / temp
    for _ in range(iters):
        L = L - np.logaddexp.reduce(L, axis=1, keepdims=True)
        ex = np.logaddexp.reduce(L, axis=0, keepdims=True)
        L = L - np.maximum(ex, 0)
    return L - np.logaddexp.reduce(L, axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--tests", required=True)
    ap.add_argument("--splits", nargs="+", default=["2_public", "2_private"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--rho", type=float, default=0.3, help="3 盤題玩家出 1 盤題的相對機率（0 = 完全排除，1 = 不用先驗）")
    ap.add_argument("--tau1", type=float, default=0.38)
    ap.add_argument("--cap1", action="store_true", help="1 盤題加完先驗後再做欄上限 1 的 Sinkhorn")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for sp in args.splits:
        z = np.load(os.path.join(args.scores, f"scores_{sp}.npz"), allow_pickle=False)
        qids = [str(x) for x in z["question_ids"]]
        S = z["scores"].astype(float)
        t = pd.read_csv(split_file(args.tests, "test", sp), dtype=str, usecols=["question_id", "num_games"]).set_index("question_id")
        ng = t.loc[qids, "num_games"].astype(int).to_numpy()
        out = np.zeros_like(S)
        m = np.isin(ng, (2, 3, 5))
        L = cap_sinkhorn(S[m])
        out[m] = L
        m3 = np.clip(np.exp(L)[ng[m] == 3].sum(0), 0, 1)
        one = ng == 1
        x = S[one] + np.log(1 - (1 - args.rho) * m3)[None, :] / args.tau1
        out[one] = cap_sinkhorn(x) if args.cap1 else x
        old = np.zeros_like(S)                      # 第一版的結果，只用來印差異
        old[m] = L
        old[one] = cap_sinkhorn(S[one])
        top5 = lambda X: np.sort(np.argsort(-X, 1)[:, :5], 1)  # noqa: E731
        print(f"{sp}：被 3 盤題認領（m3>0.5）的候選人 {int((m3 > 0.5).sum())} 位；1 盤題第一名落在這些人的比例："
              f"原始 {np.mean(m3[S[one].argmax(1)] > 0.5):.3f} → 第二版 {np.mean(m3[out[one].argmax(1)] > 0.5):.3f}；"
              f"跟第一版比，1 盤題第一名改變 {np.mean(out[one].argmax(1) != old[one].argmax(1)):.3f}、前五名集合改變 {np.mean((top5(out[one]) != top5(old[one])).any(1)):.3f}；"
              f"2/3/5 盤題第一名改變 {np.mean(out[m].argmax(1) != old[m].argmax(1)):.3f}", flush=True)
        np.savez(os.path.join(args.out, f"scores_{sp}.npz"), scores=out, question_ids=z["question_ids"], candidate_ids=z["candidate_ids"])


if __name__ == "__main__":
    main()
