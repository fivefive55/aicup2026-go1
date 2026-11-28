"""從訓練集切出一份「長得跟正式測試一模一樣」的本機驗證集。

為什麼需要：Public 排行榜只有 400 題、每天只能傳 5 次，而且最後名次看 Private。
選模型、調參數要靠本機分數，不能靠 Public。

    python tools/make_local_val.py --train training --out local_val

依官方資料說明模仿正式測試：
  * 候選池 400 人，每人 100 盤，**只用執黑**棋譜
  * 每題 5 / 10 / 15 / 20 盤（各佔 1/4），**只用執黑**棋譜
  * 每位候選人對應一題（官方只保證「正解必在候選池中」，沒說一對一，這點是推測）

產出（欄位與官方檔案相同，split 名稱為 val）：
    local_val/player_identification_test_val.csv        題目
    local_val/player_identification_candidates_val.csv  候選池
    local_val/answers_player.csv                         正解（question_id, player_id, rank）
    local_val/holdout_players.txt                        --mode unseen：訓練時要整個排除的玩家
    local_val/holdout_games.txt                          驗證集用到的棋局（rank_game_id），任何模式都要排除

--mode unseen（預設）：驗證玩家完全不出現在訓練裡，最保守。
--mode seen：驗證玩家「其他」的棋局仍留在訓練裡，模擬正式候選人也出現在訓練集的情況。
正式測試屬於哪一種目前不知道；兩種都量，差距大的話要特別留意。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import load_training  # noqa: E402

MAX_GAMES = 20
QUERY_SIZES = (5, 10, 15, 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="training")
    ap.add_argument("--out", default="local_val")
    ap.add_argument("--players", type=int, default=400)
    ap.add_argument("--gallery-games", type=int, default=100, help="候選池每人局數（官方為 100）")
    ap.add_argument("--mode", choices=["unseen", "seen"], default="unseen")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--query-sizes", type=int, nargs="+", default=list(QUERY_SIZES),
                    help="題目盤數，平均分配（加難版可以只給 5）")
    ap.add_argument("--players-from", help="只從這個檔案列的玩家裡挑（例如 local_val/holdout_players.txt："
                                           "神經網路沒看過的玩家，才能拿來嚴格評估合併神經網路的效果）")
    ap.add_argument("--allow-handicap", action="store_true",
                    help="也用讓子棋（HD 2–9）出題。預設排除：正式測試的候選與題目都沒有讓子棋"
                         "（2026/11/05 檢查 Public / Private 各 4 萬盤候選棋局，HD≥2 為 0%）")
    args = ap.parse_args()
    query_sizes = tuple(args.query_sizes)
    if max(query_sizes) > MAX_GAMES:
        sys.exit(f"--query-sizes 最大 {MAX_GAMES}")

    rng = np.random.default_rng(args.seed)
    tr = load_training(args.train, usecols=["player_id", "game_id", "color", "sgf_content", "rank"])
    # game_id 只在單一等級檔內唯一，跟 baseline 一樣用 {rank}_{game_id} 當 key
    tr["key"] = tr["rank"] + "_" + tr["game_id"]
    black = tr[tr["color"] == "B"]
    if not args.allow_handicap:
        has_hd = black["sgf_content"].str.contains(r"HD\[", regex=True)
        if not has_hd.any():
            sys.exit("訓練資料沒有 HD[n] 標記（v1.0），分不出讓子棋；請改用 v1.1，或加 --allow-handicap")
        handicap = black["sgf_content"].str.contains(r"HD\[[2-9]\]", regex=True)
        black = black[~handicap]
        print(f"排除讓子棋（HD 2–9）：{int(handicap.sum()):,} 盤黑棋")
    bpp = black.groupby("player_id").size()

    need = args.gallery_games + max(query_sizes)
    eligible = bpp[bpp >= need].index.to_numpy()
    if args.players_from:
        with open(args.players_from, encoding="utf-8") as f:
            allowed = set(f.read().split())
        eligible = np.array(sorted(p for p in eligible if p in allowed))
    if args.players_from and len(eligible) < args.players:
        print(f"指定名單裡符合條件的玩家只有 {len(eligible)} 人，就用這些人出題")
        args.players = len(eligible)
    if len(eligible) < args.players:
        sys.exit(f"執黑 ≥{need} 局的玩家只有 {len(eligible)} 人，不足 {args.players}；"
                 "請調小 --players 或 --gallery-games")

    chosen = rng.choice(eligible, size=args.players, replace=False)
    by_player = {pid: g for pid, g in black[black["player_id"].isin(chosen)].groupby("player_id")}
    sizes = np.resize(query_sizes, args.players)  # 預設 5/10/15/20 各佔 1/4
    rng.shuffle(sizes)

    order = rng.permutation(args.players)  # 打亂題號與玩家的對應
    cand_rows, q_rows, ans_rows, used_keys = [], [], [], []
    for qi, pi in enumerate(order):
        pid = chosen[pi]
        games = by_player[pid].sample(frac=1, random_state=int(rng.integers(1 << 31)))
        n_query = int(sizes[qi])
        gallery = games.iloc[:args.gallery_games]
        query = games.iloc[args.gallery_games:args.gallery_games + n_query]
        used_keys += gallery["key"].tolist() + query["key"].tolist()

        cand_id = f"val_p_{pid}"
        for g in gallery.itertuples():
            cand_rows.append({"game_id": f"val_{g.key}", "player_id": cand_id,
                              "sgf_content": g.sgf_content, "color": "B"})

        qid = f"val_{qi:06d}"
        row = {"question_id": qid, "num_games": n_query}
        for i in range(1, MAX_GAMES + 1):
            g = query.iloc[i - 1] if i <= n_query else None
            row[f"sgf_{i}"] = g.sgf_content if g is not None else None
            row[f"color_{i}"] = "B" if g is not None else None
        q_rows.append(row)
        ans_rows.append({"question_id": qid, "player_id": cand_id, "rank": games["rank"].iloc[0]})

    os.makedirs(args.out, exist_ok=True)
    pd.DataFrame(q_rows).to_csv(os.path.join(args.out, "player_identification_test_val.csv"), index=False)
    pd.DataFrame(cand_rows).to_csv(os.path.join(args.out, "player_identification_candidates_val.csv"), index=False)
    pd.DataFrame(ans_rows).to_csv(os.path.join(args.out, "answers_player.csv"), index=False)
    with open(os.path.join(args.out, "holdout_games.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(used_keys) + "\n")
    holdout_players = os.path.join(args.out, "holdout_players.txt")
    if args.mode == "unseen":
        with open(holdout_players, "w", encoding="utf-8") as f:
            f.write("\n".join(map(str, chosen)) + "\n")
    elif os.path.exists(holdout_players):
        os.remove(holdout_players)

    n_heldout = tr["player_id"].isin(chosen).sum() if args.mode == "unseen" else len(used_keys)
    print(f"本機驗證集（{args.mode}）：{args.players} 題、候選池 {args.players} 人 × {args.gallery_games} 局 → {args.out}/")
    print(f"訓練時要排除 {n_heldout:,} 局（佔訓練集 {n_heldout / len(tr):.1%}）；"
          "extract_features.py 加上 --holdout-dir 會自動處理。")


if __name__ == "__main__":
    main()
