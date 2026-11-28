"""11/20：對手側特徵用。把 v3、正式題的候選人和題目 CSV 的執色對調（B↔W），kata_dump3 就會抽「對手那一色」的每手特徵。
python opp_csv.py <movelik/data> <out_dir>
"""
import os
import sys

import pandas as pd

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
FLIP = {"B": "W", "W": "B", "b": "w", "w": "b"}
FILES = {"v3_cand": "v3/player_identification_candidates_val.csv", "v3_q": "v3/player_identification_test_val.csv",
         "pub_cand": "test2/player_identification_candidates2_public.csv", "pub_q": "test2/player_identification_test2_public.csv",
         "priv_cand": "test2/player_identification_candidates2_private.csv", "priv_q": "test2/player_identification_test2_private.csv"}
for tag, rel in FILES.items():
    d = pd.read_csv(os.path.join(src, rel), dtype=str, keep_default_na=False)
    cols = [c for c in d.columns if c == "color" or c.startswith("color_")]
    n = 0
    for c in cols:
        bad = ~d[c].isin(list(FLIP) + [""])
        assert not bad.any(), f"{rel} {c} 有不認得的執色 {d[c][bad].unique()[:5]}"
        n += int((d[c] != "").sum())
        d[c] = d[c].map(lambda x: FLIP.get(x, x))
    d.to_csv(os.path.join(out, f"{tag}.csv"), index=False)
    print(f"{tag}: {len(d)} 列，對調 {n} 個執色（欄 {cols[:3]}…）", flush=True)
open(os.path.join(out, "done"), "w").write("ok")
