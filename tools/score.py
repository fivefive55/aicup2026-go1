"""官方評分公式的本機實作。

    python tools/score.py --task player submission_player.csv local_val/answers_player.csv
    python tools/score.py --task rank   submission_rank.csv   answers_rank.csv

Player：正解在 Top-5 第 r 名得 e^-(r-1)，不在 Top-5 得 0。
Rank：完全猜中 1、差一級 e^-1、差兩級以上 0。
"""
import argparse
import math
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import RANK_TO_IDX  # noqa: E402

TOP_COLS = [f"top_{i}" for i in range(1, 6)]


def player_item_score(top5, truth):
    for r, pid in enumerate(top5[:5]):
        if pid == truth:
            return math.exp(-r)
    return 0.0


def player_score(top5_lists, truths):
    """回傳 (平均分數, Top-1 命中率, Top-5 命中率)。"""
    scores = [player_item_score(t, y) for t, y in zip(top5_lists, truths)]
    top1 = sum(t[0] == y for t, y in zip(top5_lists, truths))
    top5 = sum(y in t[:5] for t, y in zip(top5_lists, truths))
    n = len(scores)
    return sum(scores) / n, top1 / n, top5 / n


def rank_item_score(pred, truth):
    diff = abs(RANK_TO_IDX[pred] - RANK_TO_IDX[truth])
    return 1.0 if diff == 0 else math.exp(-1) if diff == 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["player", "rank"], required=True)
    ap.add_argument("submission")
    ap.add_argument("answers", help="player: question_id,player_id；rank: question_id,rank")
    args = ap.parse_args()

    sub = pd.read_csv(args.submission, dtype=str)
    ans = pd.read_csv(args.answers, dtype=str)
    df = ans.merge(sub, on="question_id", how="left")
    missing = df[TOP_COLS[0] if args.task == "player" else "pred_rank"].isna().sum()
    if missing:
        print(f"[警告] 有 {missing} 題沒有作答，以 0 分計")

    if args.task == "player":
        tops = df[TOP_COLS].fillna("").values.tolist()
        s, t1, t5 = player_score(tops, df["player_id"].tolist())
        print(f"Player score = {s:.4f}　Top-1 = {t1:.1%}　Top-5 = {t5:.1%}　（{len(df)} 題）")
    else:
        scores = [rank_item_score(p, t) if isinstance(p, str) else 0.0
                  for p, t in zip(df["pred_rank"], df["rank"])]
        print(f"Rank score = {sum(scores) / len(scores):.4f}　（{len(df)} 題）")


if __name__ == "__main__":
    main()
