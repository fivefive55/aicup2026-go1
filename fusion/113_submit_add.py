"""11/19：v16 另加新成分（112_eval_new 的「另加」模式）產生正式題上傳檔（不上傳）。
S = c ×（v16 八成分 W16 + Σ w·zrow(新成分)），c = τ(v16)/τ(新) 用 v3 開發折 1 盤題校正（跟 112、93 一樣），再結構重排（rho 0.3、tau1 0.424）。
先對帳：conf8 載入的正式題 Z@W16 要跟 eval_mv_cbk 的 v16 輸出一樣。
    python 113_submit_add.py --ver v19 --add match:A/movelik:2 --add match:A2/movelik:2
"""
import argparse
import importlib.util
import os
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from flib3 import B, NV, OUT, W7, dev_mask, load_v7, mv_cos, zrow  # noqa: E402

spec = importlib.util.spec_from_file_location("e112", os.path.join(HERE, "112_eval_new.py"))
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)

ap = argparse.ArgumentParser()
ap.add_argument("--ver", required=True)
ap.add_argument("--add", action="append", required=True, help="match:前綴:權重 或 emb:名稱:權重")
ap.add_argument("--mv", default="mvF10")
ap.add_argument("--tau1", type=float, default=0.424)
ap.add_argument("--base", help="正式題基底資料夾（預設 eval_mv_cbk\\<mv>_t0.424\\t2_hd，實際是 v18 的 F10×4；11/24 v27 用 _F3 = 真正的 v16）")
a = ap.parse_args()
EX = [(E.NS(k, key), float(w)) for k, key, w in (x.split(":") for x in a.add)]
T2 = os.path.join(B, "tests_v2", "x", "tests")
TOOLS = os.path.join(os.path.dirname(HERE), "tools")
V16DIR = a.base or os.path.join(OUT, "eval_mv_cbk", f"{a.mv}_t0.424", "t2_hd")


def run(script, *args):
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", "-W", "ignore", script, *args], capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        sys.exit(f"[錯誤] {os.path.basename(script)} 失敗：\n{r.stdout}\n{r.stderr}")
    print(r.stdout.strip(), flush=True)


# --- v3：照 93_submit_w 重建「真正的 v16」分數（conf8 的 Z@W16 是重新標準化過的版本，跟上傳的 v16 有出入）---
ODIR = os.path.join(OUT, "v9hd_cbk_test2")
p, C, base = load_v7()
cb = np.load(os.path.join(ODIR, "v3", "v7cbk", "scores_val.npz"))["scores"].astype(np.float64)
h = np.load(os.path.join(ODIR, "v3", "hd", "scores_val.npz"))
hq, hc = [str(x) for x in h["question_ids"]], [str(x) for x in h["candidate_ids"]]
ix = np.ix_([hq.index(q) for q in p.qids], [hc.index(c) for c in p.cids])
W0 = {k: W7[k] for k in ("hab", "seq", "res", "ply", "ph", "rw")}
W0.update(cbk=1.0, F=3.0, hd=0.5)
K = {k: C[k] for k in ("hab", "seq", "res", "ply", "ph", "rw")}
K["cbk"] = cb - base
K["F"] = zrow(mv_cos(np.load(os.path.join(NV, f"{a.mv}_v3.npz")), p.qids, p.cids)).astype(np.float64)
K["hd"] = zrow(h["scores"][ix].astype(np.float64))
b16 = sum(W0[k] * K[k] for k in W0)
gold, dev, ng = np.asarray(p.gold), dev_mask(p), np.asarray(p.ng)
one = dev & (ng == 1)
Ev = E.extra_sum(EX, E.new_real, "v3", [str(x) for x in p.qids], [str(x) for x in p.cids])
t16, tnew = E.S99.best_tau(b16[one], gold[one]), E.S99.best_tau((b16 + Ev)[one], gold[one])
c = t16 / tnew
d = E.official(b16 + Ev, gold) - E.official(b16, gold)
print(f"v3 開發折（真正的 v16 為基準）：+新成分 {d[dev].mean():+.4f} ± {E.se(d[dev]):.4f}（" + " ".join(f"{n}盤 {d[dev & (ng == n)].mean():+.4f}" for n in (1, 2, 3, 5))
      + f"）；尺度 τ16 {t16:.3f}、τ新 {tnew:.3f} → ×{c:.3f}", flush=True)

out_dir = os.path.join(OUT, "wsubmit", a.ver)
os.makedirs(out_dir, exist_ok=True)
for sp, tag in (("public", "pub2"), ("private", "priv2")):
    v16f = np.load(os.path.join(V16DIR, f"scores_2_{sp}.npz"))
    qids, cids = [str(x) for x in v16f["question_ids"]], [str(x) for x in v16f["candidate_ids"]]
    v16 = v16f["scores"].astype(np.float64)
    Et = E.extra_sum(EX, E.new_real, tag, qids, cids)
    S = c * (v16 + Et)
    np.savez(os.path.join(out_dir, f"scores_2_{sp}.npz"), scores=S, question_ids=np.array(qids), candidate_ids=np.array(cids))
    print(f"[{sp}] 重排前第一名跟 v16 不同 {int((S.argmax(1) != v16.argmax(1)).sum())} 題", flush=True)
run(os.path.join(HERE, "rerank_structure_v2.py"), "--scores", out_dir, "--tests", T2, "--out", out_dir + "_st", "--rho", "0.3", "--tau1", str(a.tau1))
sub = os.path.join(os.environ.get("AICUP_OUT", r"C:\Users\User\Downloads\AICUP_圍棋玩家辨識"), f"submission_{a.ver}.csv")
run(os.path.join(TOOLS, "make_submission_v2.py"), "--old", os.path.join(B, "submit_check", "fused_auto.csv"), "--new-scores", out_dir + "_st",
    "--tests", T2, "--method", "none", "--out", sub)
x, y = pd.read_csv(os.path.join(os.environ.get("AICUP_OUT", r"C:\Users\User\Downloads\AICUP_圍棋玩家辨識"), "submission_v16.csv"), dtype=str), pd.read_csv(sub, dtype=str)
cols = [f"top_{i}" for i in range(1, 6)]
assert x["question_id"].tolist() == y["question_id"].tolist()
print(f"→ {sub}：{len(y)} 列；第一名跟 v16 不同 {int((x['top_1'] != y['top_1']).sum())}（前 800 列 {int((x['top_1'] != y['top_1']).iloc[:800].sum())}）；"
      f"空值 {int(y[cols].isna().sum().sum())}；列內重複 {int((y[cols].nunique(axis=1) < 5).sum())}", flush=True)
