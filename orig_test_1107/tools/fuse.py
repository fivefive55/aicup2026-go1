"""習慣統計（tools/habits.py）+ 神經網路（predict_player.py）合併成一份分數。

習慣統計是對數似然比，題目盤數越多分數越大；神經網路是 -L2 距離，跟盤數無關。
所以神經網路先每一題標準化，再乘上「權重 × 題目盤數」，才跟習慣統計相加。

本機驗證（400 題，不重排）：習慣統計 0.9552 → 合併 w=2 為 0.9712、w=4 為 0.9731；
題目一半挑權重、另一半打分的交叉驗證平均 0.9707，挑中的權重都在 0.5–4。
預設 w=2：在交叉驗證挑中的範圍中間，不追驗證集上的最高點。

    python tools/fuse.py --habit habit_scores --nn nn_scores --tests tests --scores-dir fused --out fused_none.csv
    python tools/rerank.py fused/scores_public.npz fused/scores_private.npz --method sinkhorn --out fused_sinkhorn.csv
"""
import argparse
import os

import numpy as np
import pandas as pd


def load(path):
    z = np.load(path, allow_pickle=False)
    return z["scores"].astype(np.float64), [str(x) for x in z["question_ids"]], [str(x) for x in z["candidate_ids"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--habit", required=True, help="habits.py 的 scores_{split}.npz 所在資料夾")
    ap.add_argument("--nn", required=True, help="predict_player.py 的 scores_{split}.npz 所在資料夾")
    ap.add_argument("--tests", default="tests", help="讀題目盤數用")
    ap.add_argument("--splits", nargs="+", default=["public", "private"])
    ap.add_argument("--weight", type=float, default=2.0)
    ap.add_argument("--scores-dir", default=".")
    ap.add_argument("--out", help="不重排的提交檔")
    args = ap.parse_args()

    os.makedirs(args.scores_dir, exist_ok=True)
    rows = []
    for split in args.splits:
        H, hq, hc = load(os.path.join(args.habit, f"scores_{split}.npz"))
        N, nq, nc = load(os.path.join(args.nn, f"scores_{split}.npz"))
        if sorted(hq) != sorted(nq) or sorted(hc) != sorted(nc):
            raise SystemExit(f"{split}：兩份分數的題號或候選人不一致，是不是用了不同的測試資料？")
        N = N[np.ix_([nq.index(q) for q in hq], [nc.index(c) for c in hc])]  # 對齊到習慣統計的順序
        Nz = (N - N.mean(1, keepdims=True)) / N.std(1, keepdims=True)
        test = pd.read_csv(os.path.join(args.tests, f"player_identification_test_{split}.csv"),
                           usecols=["question_id", "num_games"], dtype={"question_id": str})
        games = test.set_index("question_id")["num_games"].reindex(hq).to_numpy(dtype=float)[:, None]
        S = H + args.weight * games * Nz
        np.savez(os.path.join(args.scores_dir, f"scores_{split}.npz"), scores=S,
                 question_ids=np.array(hq), candidate_ids=np.array(hc))
        for qid, row in zip(hq, np.argsort(-S, axis=1)[:, :5]):
            rows.append([qid] + [hc[j] for j in row])
        print(f"  {split}：{len(hq)} 題，權重 {args.weight} × 盤數，已存 scores_{split}.npz")

    if args.out:
        sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, 6)])
        sub.to_csv(args.out, index=False)
        print(f"寫出 {args.out}（{len(sub)} 列）")


if __name__ == "__main__":
    main()
