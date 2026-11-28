"""v3 評估池（11/13，三家共識）：398 位驗證玩家 + 200 位 SEQ 監看玩家（都沒參與 SEQ 的梯度更新）≈ 600 人。
  候選：每人 10 盤，黑白隨機混；棋局 ≥100 手、沒有 HD≥2。
  題目：1/2/3/5 盤各 N_EACH 題，正解從候選人中可重複抽；題目棋局與候選棋局不重疊。
  題目比正式多（降低雜訊），候選池大小跟正式一樣 → 難度一樣。
  折：依「正解玩家」分 4 折（玩家 id 的雜湊），第 3 折鎖定到 11/19；每折都保留完整候選池。
用法：make_v3_pool.py OUT_DIR SEED [N_EACH]"""
import glob
import hashlib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

base = os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go")
out, seed = sys.argv[1], int(sys.argv[2])
N_EACH = int(sys.argv[3]) if len(sys.argv) > 3 else 300
rng = np.random.default_rng(seed)
MV = re.compile(r";([BW])\[[a-s]{0,2}\]")
with open(os.path.join(base, "val_v11", "holdout_players.txt"), encoding="utf-8") as f:
    hold = set(f.read().split())
mon = set(json.load(open(os.path.join(base, "seq", "scores", "train_args.json"), encoding="utf-8"))["monitor_players"])
assert not hold & mon
players = sorted(hold | mon)
frames = []
for fp in sorted(glob.glob(os.path.join(base, "v11", "training", "train_*.csv"))):
    d = pd.read_csv(fp, dtype=str)
    frames.append(d[d["player_id"].isin(players)])
df = pd.concat(frames)
df = df[~df["sgf_content"].str.contains(r"HD\[[2-9]\]", regex=True)]
df = df[df["sgf_content"].map(lambda s: len(MV.findall(s)) >= 100)]
print(f"玩家 {len(players)}（驗證 {len(hold)} + 監看 {len(mon)}），符合條件的棋局 {len(df):,}")


def fold_of(p):
    return int(hashlib.md5(p.encode()).hexdigest(), 16) % 4


by = {p: g.sample(frac=1, random_state=int(rng.integers(1 << 30))) for p, g in df.groupby("player_id")}
cands = [p for p in players if p in by and len(by[p]) >= 15]
cand_rows, used = [], {}
for i, p in enumerate(cands):
    for k, (_, r) in enumerate(by[p].iloc[:10].iterrows()):
        cand_rows.append({"game_id": f"v3c_g_{i:04d}_{k}", "player_id": p, "sgf_content": r["sgf_content"], "color": r["color"]})
    used[p] = 10
qrows, ans = [], []
qi = 0
for n in (1, 2, 3, 5):
    made = 0
    while made < N_EACH:
        p = cands[int(rng.integers(len(cands)))]
        g = by[p].iloc[used[p]:used[p] + n]
        if len(g) < n:
            continue
        used[p] += n
        row = {"question_id": f"v3_q_{qi:04d}", "num_games": n}
        for k in range(5):
            row[f"sgf_{k + 1}"] = g.iloc[k]["sgf_content"] if k < n else ""
            row[f"color_{k + 1}"] = g.iloc[k]["color"] if k < n else ""
        qrows.append(row)
        ans.append({"question_id": row["question_id"], "player_id": p, "fold": fold_of(p), "num_games": n,
                    "source": "hold" if p in hold else "mon"})
        qi += 1
        made += 1
os.makedirs(out, exist_ok=True)
pd.DataFrame(cand_rows).to_csv(os.path.join(out, "player_identification_candidates_val.csv"), index=False)
pd.DataFrame(qrows).to_csv(os.path.join(out, "player_identification_test_val.csv"), index=False)
a = pd.DataFrame(ans)
a.to_csv(os.path.join(out, "answers_player.csv"), index=False)
with open(os.path.join(out, "holdout_players.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(players))
cnt = a["player_id"].value_counts()
c = pd.DataFrame(cand_rows)
print(f"候選 {len(cands)} 人 × 10 盤（白 {(c['color'] == 'W').mean():.2f}，HD1 {c['sgf_content'].str.contains('HD.1.').mean():.2f}）；"
      f"題目 {len(a)} 題，涉及 {len(cnt)} 人；各折題數 {a['fold'].value_counts().sort_index().tolist()}（第 3 折鎖定）")
