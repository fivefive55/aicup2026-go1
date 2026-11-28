import os
import pandas as pd, glob, json, numpy as np
B=os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go")
hold=set(open(B+r"\val_v11\holdout_players.txt").read().split())
mon=set(json.load(open(B+r"\seq\scores\train_args.json"))["monitor_players"])
used=set(pd.read_csv(os.path.join(os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data"), "train_bg.csv"),usecols=["player_id"]).player_id)|set(pd.read_csv(os.path.join(os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data"), "train_bg2.csv"),usecols=["player_id"]).player_id)|set(pd.read_csv(os.path.join(os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data"), "train_bg3.csv"),usecols=["player_id"]).player_id)
rng=np.random.default_rng(19); out=[]
for f in sorted(glob.glob(B+r"\v11\training\train_*.csv")):
    d=pd.read_csv(f,dtype=str); d=d[~d.player_id.isin(hold|mon|used)]
    d=d[~d.sgf_content.str.contains(r"HD\[[2-9]\]")]
    for col in ("B","W"):
        g=d[d.color==col].groupby("player_id").filter(lambda x: len(x)>=8)
        out.append(g.groupby("player_id").sample(n=8,random_state=1))
t=pd.concat(out); ok=t.groupby("player_id").color.nunique(); t=t[t.player_id.isin(ok[ok==2].index)]
ps=t.player_id.unique(); rng.shuffle(ps); t=t[t.player_id.isin(ps[:1500])]
t[["player_id","rank","color","sgf_content"]].to_csv(os.path.join(os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data"), "train_bg4.csv"),index=False)
print(len(t), t.player_id.nunique(), t["rank"].value_counts().to_dict())
