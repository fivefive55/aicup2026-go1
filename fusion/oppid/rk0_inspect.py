import os
import numpy as np
import pandas as pd

NV = os.path.join(os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go"), r"nv15")
for f in ("kata2_trainbg1b.npz", "kata2_trainbg2.npz", "kata2_trainbg3.npz", "kata2_trainbg4.npz", "kata2_v3.npz", "kata2_test2.npz", "kata_trainbg.npz", "kata_train2944.npz", "mvA_bg3.npz", "mvF10_v3.npz", "seq_trainbg.npz"):
    z = np.load(os.path.join(NV, f), allow_pickle=False)
    print(f, {k: (z[k].shape, str(z[k].dtype)) for k in z.files})
    if "owner" in z.files:
        o = z["owner"]
        print("   owners", len(set(o.tolist())), "例", o[:2], "kind", dict(pd.Series(z["kind"]).value_counts()) if "kind" in z.files else None)
HERE = os.path.dirname(os.path.abspath(__file__))
T = os.path.join(os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go"), r"v11\training")
rp = os.path.join(HERE, "train_player_rank.csv")
if not os.path.exists(rp):
    d = pd.concat([pd.read_csv(os.path.join(T, f), usecols=["player_id", "rank"], dtype=str) for f in sorted(os.listdir(T)) if f.startswith("train_")])
    g = d.groupby(["player_id", "rank"]).size().unstack(fill_value=0)
    g.to_csv(rp)
g = pd.read_csv(rp, dtype=str).set_index("player_id").astype(int)
print("玩家", len(g), "；出現在幾個段位：", dict((g > 0).sum(1).value_counts()), "；每段位人數", dict((g > 0).sum(0)))
