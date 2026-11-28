"""上傳前的格式檢查。每天只有 5 次上傳機會，不要浪費在格式錯誤上。

    python tools/check_submission.py --task player --tests tests submission_player.csv
    python tools/check_submission.py --task rank   --tests tests submission_rank.csv
    python tools/check_submission.py --task player --tests local_val --splits val sub_val.csv

檢查項目（對應教學簡報 EP5「提交前 10 點檢查」與 README 的提交規定）：
  * 欄位名稱正確、沒有空值
  * 列數 = 測試題數（正式為 800 = 400 public + 400 private）
  * question_id 與測試檔完全一致、順序一致、沒有重複
  * Rank：標籤只能是 D C B A 1D~6D
  * Player：五個人選互不相同，而且都在「該題所屬那一池」的候選名單裡（public 題只能填 public 候選人）
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import RANKS, SPLITS, load_tests  # noqa: E402

TOP_COLS = [f"top_{i}" for i in range(1, 6)]


def check(task, tests_dir, path, splits=SPLITS):
    errors = []
    sub = pd.read_csv(path, dtype=str, keep_default_na=False)
    expected_cols = ["question_id"] + (TOP_COLS if task == "player" else ["pred_rank"])
    if list(sub.columns) != expected_cols:
        errors.append(f"欄位應為 {expected_cols}，實際為 {list(sub.columns)}")
        return errors

    tests = load_tests(tests_dir, task, splits)
    qids = tests["question_id"].tolist()
    if len(sub) != len(qids):
        errors.append(f"列數 {len(sub)}，應為 {len(qids)}")
    if sub["question_id"].duplicated().any():
        errors.append(f"question_id 重複：{sub.loc[sub['question_id'].duplicated(), 'question_id'].tolist()[:5]}")
    missing = set(qids) - set(sub["question_id"])
    extra = set(sub["question_id"]) - set(qids)
    if missing:
        errors.append(f"缺 {len(missing)} 題，例如 {sorted(missing)[:5]}")
    if extra:
        errors.append(f"多出 {len(extra)} 個不存在的 question_id，例如 {sorted(extra)[:5]}")
    if not missing and not extra and sub["question_id"].tolist() != qids:
        errors.append("question_id 順序與測試檔不同（建議照 public → private 的原始順序）")

    empty = (sub == "").any(axis=1)
    if empty.any():
        errors.append(f"{empty.sum()} 列有空值，例如 {sub.loc[empty, 'question_id'].tolist()[:5]}")

    if task == "rank":
        bad = sub[~sub["pred_rank"].isin(RANKS)]
        if len(bad):
            errors.append(f"{len(bad)} 列的等級拼字不對（只能是 {RANKS}），例如 {bad['pred_rank'].unique()[:5].tolist()}")
        return errors

    cand = load_tests(tests_dir, "candidates", splits)
    pools = {s: set(g["player_id"]) for s, g in cand.groupby("split")}
    split_of = dict(zip(tests["question_id"], tests["split"]))
    dup_rows, wrong_pool = [], []
    for row in sub.itertuples(index=False):
        tops = [getattr(row, c) for c in TOP_COLS]
        if len(set(tops)) != 5:
            dup_rows.append(row.question_id)
        pool = pools.get(split_of.get(row.question_id), set())
        if any(t not in pool for t in tops):
            wrong_pool.append(row.question_id)
    if dup_rows:
        errors.append(f"{len(dup_rows)} 題的 Top-5 有重複人選，例如 {dup_rows[:5]}")
    if wrong_pool:
        errors.append(f"{len(wrong_pool)} 題填了不在該池候選名單的玩家（或跨池混用），例如 {wrong_pool[:5]}")
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["player", "rank"], required=True)
    ap.add_argument("--tests", default="tests")
    ap.add_argument("--splits", default=",".join(SPLITS), help="以逗號分隔，例如 public,private 或 val")
    ap.add_argument("submission")
    args = ap.parse_args()

    errors = check(args.task, args.tests, args.submission, args.splits.split(","))
    if errors:
        print("[錯誤] 不要上傳，先修正：")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("[OK] 格式檢查通過，可以上傳。（記得：排名看的是『最後一次』上傳，不是最好的那次）")


if __name__ == "__main__":
    main()
