import os
# 11/18：D10。bg1–7 的訓練玩家（規則同 mk_bg7：不含 bg1b 才有的玩家、139 位驗證玩家；v3 保留 600 人本來就不在 bg 裡，再保險排除一次），
# 每人再補最多 CAP 盤（沒抽過的盤；黑白各半，不夠用另一色補）。依玩家分 4 份：train_bg8{a,b,c,d}.csv（兩顆 GPU 各兩份）
import pandas as pd, glob, hashlib, numpy as np, sys
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 32
B = os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go")
DD = os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data")
h = lambda s: hashlib.md5(s.encode()).hexdigest()
val = set(open(DD + r"\val_players_D.txt").read().split())
ho = set(open(B + r"\bench\v3_8001\holdout_players.txt").read().split())
used, players = set(), set()
for f in glob.glob(DD + r"\train_bg*.csv"):
    if "bg8" in f: continue
    x = pd.read_csv(f, usecols=["player_id", "sgf_content"], dtype=str)
    used |= set(x.sgf_content.map(h))
    if not f.endswith("bg1b.csv"): players |= set(x.player_id)
players -= val | ho
d = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(B + r"\v11\training\train_*.csv"))])
d = d[d.player_id.isin(players)]
d = d[~d.sgf_content.str.contains(r"HD\[[2-9]\]", regex=True)]
d = d[~d.sgf_content.map(h).isin(used)]
out = []
for p, g in d.groupby("player_id"):
    g = g.sample(frac=1, random_state=8)
    bl, wh = g[g.color == "B"], g[g.color == "W"]
    nb = min(CAP // 2, len(bl)); nw = min(CAP - nb, len(wh)); nb = min(CAP - nw, len(bl))
    out.append(pd.concat([bl.head(nb), wh.head(nw)]))
t = pd.concat(out)[["player_id", "rank", "color", "sgf_content"]]
assert not (set(t.player_id) & (val | ho))
ps = np.array(sorted(t.player_id.unique())); np.random.default_rng(8).shuffle(ps)
for i, s in enumerate("abcd"):
    part = set(ps[i::4])
    t[t.player_id.isin(part)].to_csv(DD + rf"\train_bg8{s}.csv", index=False)
    print(s, int(t.player_id.isin(part).sum()))
print("CAP", CAP, "已抽過的盤", len(used), "候選玩家", len(players), "補的盤", len(t), "玩家", t.player_id.nunique(),
      "每人補幾盤", t.player_id.value_counts().describe().round(1).to_dict())
