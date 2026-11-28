"""把幾個神經網路的分數平均成一個（每個模型先逐題 z-score，平均後再 z-score 一次）。
2026/11/06 本機：習慣 v2 + (E5 + 序列模型)/2，hung_sk 錯題 local_val / n1 / n3 / n5 = 2 / 220 / 56 / 4
（只用 E5：2 / 220 / 62 / 8；只用序列模型：2 / 223 / 50 / 3，n1 變差）。

    python tools/avg_scores.py --inputs out/scores_nn out/scores_seq --out out/scores_nnavg --splits public private
"""
import argparse
import os

import numpy as np


def zrow(M):
    return (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="每個模型一個資料夾（裡面有 scores_{split}.npz）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", nargs="+", default=["public", "private"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for sp in args.splits:
        mats, qids, cids = [], None, None
        for d in args.inputs:
            z = np.load(os.path.join(d, f"scores_{sp}.npz"), allow_pickle=False)
            q, c = [str(x) for x in z["question_ids"]], [str(x) for x in z["candidate_ids"]]
            if qids is None:
                qids, cids = q, c
            if set(q) != set(qids) or set(c) != set(cids):
                raise SystemExit(f"{d} 的 {sp} 題號或候選人跟第一個模型不一樣")
            mats.append(zrow(z["scores"][np.ix_([q.index(x) for x in qids], [c.index(x) for x in cids])].astype(float)))
        M = zrow(sum(mats) / len(mats))
        np.savez(os.path.join(args.out, f"scores_{sp}.npz"), scores=M, question_ids=np.array(qids), candidate_ids=np.array(cids))
        print(f"{sp}：{len(args.inputs)} 個模型平均 → {M.shape}")


if __name__ == "__main__":
    main()
