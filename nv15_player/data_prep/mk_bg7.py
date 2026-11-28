import os
# 11/17 晚：D7 上傳 +0.0085 → 再加深。bg1–6 的所有訓練玩家（不含 139 位驗證玩家），每人再補最多 16 盤（沒抽過的盤；黑白各 8，不夠用另一色補）。
# 分兩半（依玩家）：train_bg7a.csv（GPU 0 先抽）、train_bg7b.csv（D8 跑完後 GPU 1 抽）
import pandas as pd, glob, hashlib, numpy as np
B = os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go")
DD = os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data")
h = lambda s: hashlib.md5(s.encode()).hexdigest()
val = set(open(DD + r"\val_players_D.txt").read().split())
used, players = set(), set()
for f in glob.glob(DD + r"\train_bg*.csv"):
    x = pd.read_csv(f, usecols=["player_id", "sgf_content"], dtype=str)
    used |= set(x.sgf_content.map(h))
    if not f.endswith("bg1b.csv"): players |= set(x.player_id)
players -= val
d = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(B + r"\v11\training\train_*.csv"))])
d = d[d.player_id.isin(players)]
d = d[~d.sgf_content.str.contains(r"HD\[[2-9]\]", regex=True)]
d = d[~d.sgf_content.map(h).isin(used)]
out = []
for p, g in d.groupby("player_id"):
    g = g.sample(frac=1, random_state=7)
    bl, wh = g[g.color == "B"], g[g.color == "W"]
    nb = min(8, len(bl)); nw = min(16 - nb, len(wh)); nb = min(16 - nw, len(bl))
    out.append(pd.concat([bl.head(nb), wh.head(nw)]))
t = pd.concat(out)[["player_id", "rank", "color", "sgf_content"]]
ps = np.array(sorted(t.player_id.unique())); np.random.default_rng(7).shuffle(ps)
half = set(ps[: len(ps) // 2])
t[t.player_id.isin(half)].to_csv(DD + r"\train_bg7a.csv", index=False)
t[~t.player_id.isin(half)].to_csv(DD + r"\train_bg7b.csv", index=False)
print("已抽過的盤", len(used), "候選玩家", len(players), "補的盤", len(t), "玩家", t.player_id.nunique(),
      "兩半", int(t.player_id.isin(half).sum()), int((~t.player_id.isin(half)).sum()),
      "每人補幾盤", t.player_id.value_counts().describe().round(1).to_dict())

