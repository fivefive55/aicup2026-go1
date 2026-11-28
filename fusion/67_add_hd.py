"""把 HD 成分加進一份合併分數：out = scores + w·zrow(HD)。之後再接 rerank_structure_v2.py。
    python 67_add_hd.py --scores V7_DIR --hd fable\\hd_term_test2 --out DIR [--w 0.5] [--splits 2_public 2_private]"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import zrow  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scores", required=True)
ap.add_argument("--hd", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--w", type=float, default=0.5)
ap.add_argument("--splits", nargs="+", default=["2_public", "2_private"])
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
for sp in a.splits:
    z = np.load(os.path.join(a.scores, f"scores_{sp}.npz"), allow_pickle=False)
    h = np.load(os.path.join(a.hd, f"scores_{sp}.npz"), allow_pickle=False)
    assert (z["question_ids"] == h["question_ids"]).all() and (z["candidate_ids"] == h["candidate_ids"]).all()
    S = z["scores"].astype(float)
    out = S + a.w * zrow(h["scores"].astype(float))
    np.savez(os.path.join(a.out, f"scores_{sp}.npz"), scores=out, question_ids=z["question_ids"], candidate_ids=z["candidate_ids"])
    print(f"{sp}：加 {a.w}·zrow(HD)，第一名改變 {np.mean(out.argmax(1) != S.argmax(1)):.3f}", flush=True)
