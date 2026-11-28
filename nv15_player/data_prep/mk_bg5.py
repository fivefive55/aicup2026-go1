import os
# 11/17 第一段補抽：D（k3_owners 5,416 人）沒看過的玩家，每人最多 16 盤（黑白各 8，不夠就用另一色補），至少 8 盤。
# 排除：v3 評估池保留玩家、val_v11 保留玩家、SEQ 監看玩家、讓子 2–9；跟 D 玩家或其他新人是分身的新人丟掉。
import pandas as pd, glob, json, numpy as np
B = os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go")
hold = set(open(B + r"\bench\v3_8001\holdout_players.txt").read().split()) | set(open(B + r"\val_v11\holdout_players.txt").read().split())
mon = set(json.load(open(B + r"\seq\scores\train_args.json"))["monitor_players"])
seen = set(open(os.path.join(os.environ.get("AICUP_PKGFT", r"C:\aicup_work\pkg_ft"), "k3_owners.txt")).read().split())
d = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob(B + r"\v11\training\train_*.csv"))])
d = d[~d.player_id.isin(hold | mon | seen)]
d = d[~d.sgf_content.str.contains(r"HD\[[2-9]\]", regex=True)]
cnt = d.player_id.value_counts()
cand = set(cnt[cnt >= 8].index)
tw = pd.read_csv(B + r"\fable\64_train_twins.csv", dtype=str)
drop = set()
for a, b in zip(tw.player_a, tw.player_b):
    for x, y in ((a, b), (b, a)):
        if x in cand and x not in drop and (y in seen or (y in cand and y not in drop)):
            drop.add(x)
            break
cand -= drop
out = []
for p, g in d[d.player_id.isin(cand)].groupby("player_id"):
    g = g.sample(frac=1, random_state=5)
    bl, wh = g[g.color == "B"], g[g.color == "W"]
    nb = min(8, len(bl)); nw = min(16 - nb, len(wh)); nb = min(16 - nw, len(bl))
    out.append(pd.concat([bl.head(nb), wh.head(nw)]))
t = pd.concat(out)
t[["player_id", "rank", "color", "sgf_content"]].to_csv(os.path.join(os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data"), "train_bg5.csv"), index=False)
print("盤數", len(t), "玩家", t.player_id.nunique(), "分身丟", len(drop), "每人盤數", t.player_id.value_counts().describe().round(1).to_dict())
