"""11/11 之後的提交檔：原測試集 800 題 + 新增測試集 800 題 = 1,600 列。
原題：用原本的提交檔（例如 fused_auto.csv，800 列）；新題：用新增測試集的分數 npz（scores_2_public.npz、scores_2_private.npz）
依分數取前 5 名（--method 指定重排；新題不是一人一題，預設 none）。最後照官方 README 的規則檢查：
1,600 列、題號齊全且不重複、前綴一致、五個相異、都在該題所屬的候選檔裡。

    python tools/make_submission_v2.py --old fused_auto.csv --new-scores out/scores_new --tests tests --out submission_v2.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from rerank import rerank, sinkhorn_marg  # noqa: E402


def top5(scores, cids):
    return [[cids[j] for j in row] for row in np.argsort(-scores, axis=1)[:, :5]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="原測試集的提交檔（800 列）")
    ap.add_argument("--new-scores", required=True, help="新增測試集分數的資料夾（scores_2_public.npz、scores_2_private.npz）")
    ap.add_argument("--tests", required=True, help="官方測試資料夾（檢查用）")
    ap.add_argument("--method", default="none", help="新題的重排：none / cap2（每人最多 2 題的 Sinkhorn）/ 其他 rerank.py 的方法")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    old = pd.read_csv(args.old, dtype=str)
    rows = [old]
    for sp in ("public", "private"):
        z = np.load(os.path.join(args.new_scores, f"scores_2_{sp}.npz"), allow_pickle=False)
        S, q, c = z["scores"].astype(float), [str(x) for x in z["question_ids"]], [str(x) for x in z["candidate_ids"]]
        R = sinkhorn_marg(S, 2.0, 0.05, cap=True) if args.method == "cap2" else rerank(S, args.method, 0.05)
        df = pd.DataFrame(top5(R, c), columns=[f"top_{i}" for i in range(1, 6)])
        df.insert(0, "question_id", q)
        rows.append(df)
    sub = pd.concat(rows, ignore_index=True)

    # --- 檢查（官方 README_player_identification_v2.md 的作答規則） ---
    problems = []
    need = {}
    for kind, name in (("", "player_identification_test_{}.csv"), ("2", "player_identification_test2_{}.csv")):
        for sp in ("public", "private"):
            t = pd.read_csv(os.path.join(args.tests, name.format(sp)), usecols=["question_id"], dtype=str)
            cand = pd.read_csv(os.path.join(args.tests, f"player_identification_candidates{kind}_{sp}.csv"), usecols=["player_id"], dtype=str)
            pool = set(cand["player_id"])
            for qid in t["question_id"]:
                need[qid] = pool
    if len(sub) != 1600:
        problems.append(f"列數 {len(sub)}，應該是 1600")
    if sub["question_id"].duplicated().any():
        problems.append(f"題號重複 {sub['question_id'].duplicated().sum()} 個")
    missing = set(need) - set(sub["question_id"])
    if missing:
        problems.append(f"缺題 {len(missing)}，例如 {sorted(missing)[:3]}")
    for _, r in sub.iterrows():
        picks = [r[f"top_{i}"] for i in range(1, 6)]
        pool = need.get(r["question_id"], set())
        if len(set(picks)) != 5 or any(not isinstance(p, str) or p not in pool for p in picks):
            problems.append(f"{r['question_id']} 的前 5 名有重複、空白或不在該題的候選檔裡")
            break
        if any(p.split("_p_")[0] != r["question_id"].split("_q_")[0] for p in picks):
            problems.append(f"{r['question_id']} 的前綴跟玩家不一致")
            break
    if problems:
        sys.exit("[錯誤] " + "；".join(problems))
    sub.to_csv(args.out, index=False)
    print(f"[OK] {args.out}：1600 列，四份題目都齊全、前綴與候選檔都正確（新題重排：{args.method}）")


if __name__ == "__main__":
    main()
