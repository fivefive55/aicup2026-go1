"""實驗用：一個 scores_val.npz → 4 種比對方式的本機分數，附加到結果表。

    python tools/eval_scores.py experiments/E1/scores_ep5/scores_val.npz --answers local_val/answers_player.csv \
        --exp E1 --epoch 5 --results experiments/results.csv

比對方式（都不用重新推論，直接用 npz 裡存的 embedding）：
  l2        平均 embedding 的 L2 距離（官方 baseline）
  l2+sk     l2 再做 Sinkhorn 一對一重排序
  cos       平均後重新 L2 normalize，改用 cosine（predict_player.py --renorm）
  cos+sk    cos 再做 Sinkhorn
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import topk_from_scores  # noqa: E402
from rerank import sinkhorn  # noqa: E402
from score import player_score  # noqa: E402

TEMP = 0.05


def variants(z):
    Q, C = z["query_emb"].astype(np.float64), z["cand_emb"].astype(np.float64)
    l2 = -np.linalg.norm(Q[:, None, :] - C[None, :, :], axis=2)
    Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    Cn = C / np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-12)
    cos = Qn @ Cn.T
    return {"l2": l2, "l2+sk": sinkhorn(l2, TEMP), "cos": cos, "cos+sk": sinkhorn(cos, TEMP)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz")
    ap.add_argument("--answers", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--results", required=True, help="結果表 CSV（同一個 exp+epoch 會覆蓋舊的）")
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)
    qids = [str(x) for x in z["question_ids"]]
    cids = [str(x) for x in z["candidate_ids"]]
    ans = pd.read_csv(args.answers, dtype=str)
    truth = dict(zip(ans["question_id"], ans["player_id"]))
    gold = [truth[q] for q in qids]

    rows = []
    for name, s in variants(z).items():
        score, t1, t5 = player_score(topk_from_scores(s, cids), gold)
        rows.append({"exp": args.exp, "epoch": args.epoch, "method": name,
                     "score": round(score, 4), "top1": round(t1, 4), "top5": round(t5, 4)})
        print(f"  {args.exp} ep{args.epoch}  {name:<7} score={score:.4f}  Top-1={t1:.1%}  Top-5={t5:.1%}")

    new = pd.DataFrame(rows)
    if os.path.exists(args.results):
        old = pd.read_csv(args.results, dtype={"exp": str})
        old = old[~((old["exp"] == args.exp) & (old["epoch"] == args.epoch))]
        new = pd.concat([old, new], ignore_index=True)
    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    new.to_csv(args.results, index=False)


if __name__ == "__main__":
    main()
