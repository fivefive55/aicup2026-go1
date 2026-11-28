import os
import pandas as pd, glob
B=os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go")
b1=pd.read_csv(os.path.join(os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data"), "train_bg.csv"),dtype=str)
have=set(b1.sgf_content); ps=set(b1.player_id); out=[]
for f in sorted(glob.glob(B+r"\v11\training\train_*.csv")):
    d=pd.read_csv(f,dtype=str); d=d[d.player_id.isin(ps)&~d.sgf_content.isin(have)&~d.sgf_content.str.contains(r"HD\[[2-9]\]")]
    for col in ("B","W"):
        g=d[d.color==col]; g=g[g.groupby("player_id").player_id.transform("size")>=8]
        out.append(g.groupby("player_id").sample(n=8,random_state=3))
t=pd.concat(out); ok=t.groupby("player_id").color.nunique(); t=t[t.player_id.isin(ok[ok==2].index)]
t[["player_id","rank","color","sgf_content"]].to_csv(os.path.join(os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data"), "train_bg1b.csv"),index=False)
print(len(t), t.player_id.nunique())
