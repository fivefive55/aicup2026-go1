import os
import pandas as pd, json
d=pd.read_csv(os.path.join(os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go"), r"train_sample_emb.csv"),dtype=str)
mon=set(json.load(open(os.path.join(os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go"), r"seq\scores\train_args.json")))["monitor_players"])
d=d[~d.player_id.isin(mon)]; d.to_csv(os.path.join(os.environ.get("AICUP_NV15DATA", r"C:\aicup_work\nv15_player\data"), "train_bg.csv"),index=False); print(len(d), d.player_id.nunique())
