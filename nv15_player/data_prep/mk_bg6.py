import os
# 11/17 加深：D 的 5,416 位玩家，每人再補最多 16 盤（D 沒用過的盤；黑白各 8，不夠用另一色補）→ 每人最多 32 盤。
# 分成兩半（依玩家），兩張 GPU 各抽一半：train_bg6a.csv、train_bg6b.csv
import pandas as pd, glob, hashlib, numpy as np
B = os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go")
seen = set(open(os.path.join(os.environ.get("AICUP_PKGFT", r"C:\aicup_work\pkg_ft"), "k3_owners.txt")).read().split())
h = lambda s: hashlib.md5(s.encode()).hexdigest()
used = set()
for f in glob.glob(os.path.join(os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data"), "train_bg*.csv")):
    if f.endswith(("bg5.csv", "bg6a.csv", "bg6b.csv")):
        continue
    used |= set(pd.read_csv(f, usecols=["sgf_content"], dtype=str).sgf_content.map(h))
d = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(B + r"\v11\training\train_*.csv"))])
d = d[d.player_id.isin(seen)]
d = d[~d.sgf_content.str.contains(r"HD\[[2-9]\]", regex=True)]
d = d[~d.sgf_content.map(h).isin(used)]
out = []
for p, g in d.groupby("player_id"):
    g = g.sample(frac=1, random_state=6)
    bl, wh = g[g.color == "B"], g[g.color == "W"]
    nb = min(8, len(bl)); nw = min(16 - nb, len(wh)); nb = min(16 - nw, len(bl))
    out.append(pd.concat([bl.head(nb), wh.head(nw)]))
t = pd.concat(out)[["player_id", "rank", "color", "sgf_content"]]
ps = np.array(sorted(t.player_id.unique())); np.random.default_rng(6).shuffle(ps)
half = set(ps[: len(ps) // 2])
t[t.player_id.isin(half)].to_csv(os.path.join(os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data"), "train_bg6a.csv"), index=False)
t[~t.player_id.isin(half)].to_csv(os.path.join(os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data"), "train_bg6b.csv"), index=False)
print("D 用過的盤", len(used), "補的盤", len(t), "玩家", t.player_id.nunique(),
      "兩半", int(t.player_id.isin(half).sum()), int((~t.player_id.isin(half)).sum()),
      "每人補幾盤", t.player_id.value_counts().describe().round(1).to_dict())
