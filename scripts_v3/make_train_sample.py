"""給 CPU 後端學習用的訓練玩家樣本：1,500 位（不含 400 位驗證玩家），每人 8 盤黑 + 8 盤白，≥100 手、沒有讓子。附段位。"""
import glob
import os
import re

import numpy as np
import pandas as pd

base = os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go")
MV = re.compile(r";([BW])\[[a-s]{0,2}\]")
with open(os.path.join(base, "val_v11", "holdout_players.txt"), encoding="utf-8") as f:
    hold = set(f.read().split())
df = pd.concat(pd.read_csv(fp, dtype=str) for fp in sorted(glob.glob(os.path.join(base, "v11", "training", "train_*.csv"))))
df = df[~df["player_id"].isin(hold) & ~df["sgf_content"].str.contains(r"HD\[[2-9]\]", regex=True)]
df = df[df["sgf_content"].map(lambda s: len(MV.findall(s)) >= 100)]
cnt = df.groupby(["player_id", "color"]).size().unstack(fill_value=0)
ok = cnt[(cnt.get("B", 0) >= 8) & (cnt.get("W", 0) >= 8)].index.tolist()
rng = np.random.default_rng(42)
pick = set(rng.choice(sorted(ok), min(1500, len(ok)), replace=False))
sub = df[df["player_id"].isin(pick)].sample(frac=1, random_state=42)
out = sub.groupby(["player_id", "color"]).head(8)
out = out[["player_id", "rank", "color", "sgf_content"]]
out.to_csv(os.path.join(base, "train_sample_emb.csv"), index=False)
print(f"符合條件的玩家 {len(ok)}，抽 {out['player_id'].nunique()} 位、{len(out):,} 盤；段位 {dict(out.drop_duplicates('player_id')['rank'].value_counts().sort_index())}")
