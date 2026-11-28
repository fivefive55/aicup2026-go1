"""從 player_index.json 篩出要訓練的棋局：只留某一色、和 / 或排除讓子棋。

    # 只用執黑（測試資料只有執黑）
    python tools/filter_index.py --train training --index player_index.json --color black --out player_index_black.json
    # 黑白都用、但排除讓子棋（HD 2–9）
    python tools/filter_index.py --train training --index player_index.json --color both --no-handicap --out player_index_nohd.json

為什麼排除讓子棋（--no-handicap）：官方 Q&A Q13，讓子棋的讓子石沒有記在棋譜裡、黑白標記相反，
神經網路看到的盤面是錯的；而正式測試的候選與題目都沒有讓子棋（HD≥2 為 0%）。需要 v1.1 的訓練資料（有 HD[n]）。
局數少於 2 的玩家會被拿掉（triplet / GE2E 的正例要兩局）。
"""
import argparse
import glob
import json
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="training")
    ap.add_argument("--index", required=True)
    ap.add_argument("--color", choices=["black", "white", "both"], default="black")
    ap.add_argument("--no-handicap", action="store_true", help="排除讓子棋（HD 2–9）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = [f for f in glob.glob(os.path.join(args.train, "train_*.csv")) if not os.path.basename(f).startswith("._")]
    cols = ["game_id", "rank", "color"] + (["sgf_content"] if args.no_handicap else [])
    df = pd.concat([pd.read_csv(f, usecols=cols, dtype=str) for f in files])
    ok = pd.Series(True, index=df.index)
    if args.color != "both":
        # color 欄位是 B / W
        ok &= df["color"].str.upper().str[0] == args.color[0].upper()
    if args.no_handicap:
        if not df["sgf_content"].str.contains(r"HD\[", regex=True).any():
            raise SystemExit("訓練資料沒有 HD[n] 標記（v1.0），分不出讓子棋；請先更新成 v1.1")
        hd = df["sgf_content"].str.contains(r"HD\[[2-9]\]", regex=True)
        print(f"排除讓子棋：{int((hd & ok).sum()):,} 盤")
        ok &= ~hd
    keep = set((df["rank"] + "_" + df["game_id"])[ok])

    with open(args.index, encoding="utf-8") as f:
        index = json.load(f)
    out = {p: [k for k in ks if k in keep] for p, ks in index.items()}
    out = {p: ks for p, ks in out.items() if len(ks) >= 2}
    if len(out) < 2:
        raise SystemExit(f"過濾後只剩 {len(out)} 位玩家，檢查 training 的 color 欄位")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    n_in, n_out = sum(map(len, index.values())), sum(map(len, out.values()))
    label = args.color + ("、排除讓子棋" if args.no_handicap else "")
    print(f"{label}：{len(index):,} → {len(out):,} 位玩家，{n_in:,} → {n_out:,} 局 → {args.out}")


if __name__ == "__main__":
    main()
