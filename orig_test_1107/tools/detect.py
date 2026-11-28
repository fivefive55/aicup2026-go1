"""拿到新的測試資料時先跑：檢查題目長什麼樣子、有沒有被動過手腳（不需要正解、不需要 GPU）。

    python tools/detect.py --tests tests/某資料夾 [--splits public private ...]

每一池印：
  題數 / 候選人數 / 每題盤數分布 / 題目與候選人的黑白比例 / 讓子棋（HD≥2）比例
  擺子（AB/AW，代表開局被拿掉、從中盤開始）比例、第一手是不是常見的角落位置
  旋轉檢查：題目與候選人「黑棋第一手在哪個角」的分布差多少（總變異距離）
    ——原始資料大多數人第一手下在同一個角；題目被隨機旋轉的話，4 個角會變平均
  （結構偵測要用分數，SUBMIT.bat 在重排那一步會印）
2026/11/07 壓力測試：題目被旋轉 → 習慣統計錯題 20 → 278；開局被拿掉 → 373（400 題）。
"""
import argparse
import json
import os
import re
from collections import Counter

import pandas as pd

MV = re.compile(r";([BW])\[([a-s])([a-s])\]")
# 旋轉門檻：原樣 0.01、隨機旋轉 0.58（壓力測試，400 題 × 5 盤）；取中間偏低，寧可多判成旋轉：
# 判成旋轉的代價是習慣統計 hung_sk 錯題 20 → 35，漏判的代價是 20 → 278
ROT_TV = 0.15
L = "abcdefghijklmnopqrs"


def first_black_corner(sgf):
    m = next((m for m in MV.finditer(sgf) if m.group(1) == "B"), None)
    if not m:
        return None
    x, y = L.index(m.group(2)), L.index(m.group(3))
    if x == 9 or y == 9:
        return "中線"
    return ("左" if x < 9 else "右") + ("上" if y < 9 else "下")


def corner_dist(sgfs):
    c = Counter(first_black_corner(s) for s in sgfs)
    c.pop(None, None)
    n = sum(c.values()) or 1
    return {k: v / n for k, v in c.items()}


def tv(a, b):
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0) - b.get(k, 0)) for k in keys)


def describe(tests, split):
    cand = pd.read_csv(os.path.join(tests, f"player_identification_candidates_{split}.csv"), dtype=str)
    test = pd.read_csv(os.path.join(tests, f"player_identification_test_{split}.csv"), dtype=str)
    games, colors = [], []
    for _, r in test.iterrows():
        for i in range(1, int(r["num_games"]) + 1):
            s = r.get(f"sgf_{i}")
            if isinstance(s, str) and s.strip():
                games.append(s)
                colors.append(str(r.get(f"color_{i}", "?")).upper()[:1])
    cs = cand["sgf_content"].dropna().tolist()
    hd = lambda ss: sum(bool(re.search(r"HD\[[2-9]\]", s)) for s in ss) / max(1, len(ss))  # noqa: E731
    setup = lambda ss: sum(bool(re.search(r"A[BW]\[", s)) for s in ss) / max(1, len(ss))  # noqa: E731
    qd, cd = corner_dist(games), corner_dist(cs)
    d = tv(qd, cd)
    print(f"\n=== {split} ===")
    print(f"題數 {len(test)}、候選人 {cand['player_id'].nunique()}（候選棋局 {len(cand)}，每人 {len(cand) / max(1, cand['player_id'].nunique()):.1f} 盤）")
    print(f"每題盤數：{dict(sorted(Counter(test['num_games'].astype(int)).items()))}")
    print(f"題目棋局顏色：{dict(Counter(colors))}；候選棋局顏色：{dict(Counter(cand['color'].str.upper().str[:1]))}")
    print(f"讓子棋（HD≥2）：題目 {hd(games):.1%}、候選 {hd(cs):.1%}")
    print(f"擺子（AB/AW，開局被拿掉？）：題目 {setup(games):.1%}、候選 {setup(cs):.1%}")
    fmt = lambda dd: "、".join(f"{k} {v:.0%}" for k, v in sorted(dd.items(), key=lambda kv: -kv[1]))  # noqa: E731
    print(f"黑棋第一手的角落：題目 {fmt(qd)}")
    print(f"                  候選 {fmt(cd)}")
    print(f"兩者差距（總變異距離）{d:.3f}  ← 原樣約 0.01（2026/10/30 版正式測試）；題目被隨機旋轉約 0.58；門檻 {ROT_TV}")
    flags = []
    if d > ROT_TV:
        flags.append(f"題目的第一手角落分布跟候選人差很多（{d:.2f} > {ROT_TV}）：題目很可能被旋轉 / 翻轉 → 習慣統計改用統一方向（--canonical）")
    if setup(games) > 0.05:
        flags.append("題目有擺子：開局可能被拿掉 → 習慣統計的開局特徵會失效，倚重神經網路")
    if hd(games) > 0.05:
        flags.append("題目有讓子棋")
    if set(colors) - {"B"}:
        flags.append("題目有白棋")
    return flags, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tests", required=True)
    ap.add_argument("--splits", nargs="+")
    ap.add_argument("--json", help="把判斷結果寫成 json（SUBMIT.bat 讀它決定要不要 --canonical）")
    args = ap.parse_args()
    splits = args.splits or sorted(f[len("player_identification_test_"):-4] for f in os.listdir(args.tests)
                                   if f.startswith("player_identification_test_") and f.endswith(".csv"))
    rotated = False
    for sp in splits:
        flags, d = describe(args.tests, sp)
        rotated |= d > ROT_TV
        for f in flags:
            print(f"  [注意] {f}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump({"rotated": rotated}, f)


if __name__ == "__main__":
    main()
