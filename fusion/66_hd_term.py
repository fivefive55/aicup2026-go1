"""實驗 66：HD 標頭當成獨立的小成分（放寬門檻後重新看）。
每盤的 HD（0／非 0）→ 候選人的 HD 比例（Beta 平滑，先驗 = 全池比例、強度 a）→ 題目各盤的伯努利對數似然和。
在 v3 真題（開發折 0–2，兩折挑權重、第三折測）與三個留 n 盤自測題庫上，看加進 v7 的增益；也看疊在出題結構重排之後還有沒有。
另外輸出正式題目的 HD 分數矩陣（fable\\hd_term_test2\\scores_2_{public,private}.npz），當一個成分用。"""
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import B, OUT, lofo_add, official, zrow  # noqa: E402
from flib3 import KEYS, W7, load_lno, load_v7  # noqa: E402

HDre = re.compile(r"HD\[(\d+)\]")
PLAN = [1, 1, 1, 1, 2, 2, 3, 3, 5]


def hd_of(s):
    m = HDre.search(s)
    return 1.0 if (m and m.group(1) != "0") else 0.0


def score(qh, ck, cn, p0, a):
    """qh：每題的 HD 值清單；ck、cn：候選人的 HD=1 盤數與總盤數。"""
    p = (ck + a * p0 * 2) / (cn + a * 2)
    k = np.array([sum(h) for h in qh])[:, None]
    n = np.array([len(h) for h in qh])[:, None]
    return k * np.log(p)[None, :] + (n - k) * np.log(1 - p)[None, :]


def read_tests(cand_csv, test_csv):
    c = pd.read_csv(cand_csv, dtype=str, keep_default_na=False)
    t = pd.read_csv(test_csv, dtype=str, keep_default_na=False)
    c["hd"] = c["sgf_content"].map(hd_of)
    g = c.groupby("player_id")["hd"].agg(["sum", "count"])
    qh = {r["question_id"]: [hd_of(r[f"sgf_{i}"]) for i in range(1, int(r["num_games"]) + 1)] for _, r in t.iterrows()}
    return g, qh, float(c["hd"].mean())


# ---------- v3 真題 ----------
p, C, base = load_v7()
d = os.path.join(B, "bench", "v3_8001")
tf = [f for f in os.listdir(d) if f.startswith("player_identification_test") and f.endswith(".csv")]
print("v3 題目檔：", tf)
g, qh, p0 = read_tests(os.path.join(d, "player_identification_candidates_val.csv"), os.path.join(d, tf[0]))
ck, cn = g.loc[p.cids, "sum"].to_numpy(), g.loc[p.cids, "count"].to_numpy()
print(f"v3：HD=1 的比例 {p0:.3f}")
for a in (0.5, 1.0, 2.0):
    S = score([qh[q] for q in p.qids], ck, cn, p0, a)
    lofo_add(p, base, zrow(S), grid=(0, 0.25, 0.5, 0.75, 1.0, 1.5), name=f"v3 真題：v7 + w·HD（a={a}）")
S = score([qh[q] for q in p.qids], ck, cn, p0, 1.0)
dev = np.isin(p.fold, (0, 1, 2))
b = official(base, p.gold)
for w in (0.25, 0.5, 0.75, 1.0):
    dd = official(base + w * zrow(S), p.gold) - b
    print(f"   固定 w={w}：Δ {dd[dev].mean():+.4f}  各折 " + " ".join(f"{dd[p.fold == f].mean():+.4f}" for f in (0, 1, 2))
          + "  | " + " ".join(f"{n}盤 {dd[dev & (p.ng == n)].mean():+.4f}" for n in (1, 2, 3, 5)))

# ---------- 留 n 盤自測 ----------
SRC = {"pub2": B + r"\tests_v2\x\tests\player_identification_candidates2_public.csv",
       "priv2": B + r"\tests_v2\x\tests\player_identification_candidates2_private.csv",
       "v3": B + r"\bench\v3_8001\player_identification_candidates_val.csv"}
w7 = np.array([W7[k] for k in KEYS], np.float32)
tw = np.load(os.path.join(OUT, "61_twins.npz"))
print("\n留 n 盤自測：v7 + w·zrow(HD)（a=1）；Δ 混合｜1／2／3／5 盤｜只算正解沒有分身的題")
for name, csv in SRC.items():
    cand = pd.read_csv(csv, dtype=str, keep_default_na=False)
    cids = sorted(cand["player_id"].unique())
    ci = {c: i for i, c in enumerate(cids)}
    rows_of = {c: gg.index.to_numpy() for c, gg in cand.groupby("player_id", sort=False)}
    rng = np.random.default_rng(20261116)
    Qc, QH = [], []
    for c in cids:
        for n in PLAN:
            Qc.append(ci[c])
            QH.append(rng.choice(rows_of[c], n, replace=False))
    L = load_lno(name)
    gold, ng = L["gold"], L["ng"]
    assert (gold == np.array(Qc)).all()
    hd = cand["sgf_content"].map(hd_of).to_numpy()
    gc = np.array([ci[c] for c in cand["player_id"]])
    ck, cn = np.bincount(gc, hd, len(cids)), np.bincount(gc, minlength=len(cids)).astype(float)
    p0 = hd.mean()
    S = np.zeros((len(gold), len(cids)))
    for q, h in enumerate(QH):
        k, n = ck.copy(), cn.copy()
        k[gold[q]] -= hd[h].sum()
        n[gold[q]] -= len(h)
        pp = (k + p0 * 2) / (n + 2)
        S[q] = hd[h].sum() * np.log(pp) + (len(h) - hd[h].sum()) * np.log(1 - pp)
    S7 = (np.stack([L[k] for k in KEYS], -1) @ w7).astype(np.float64)
    b = official(S7, gold)
    clean = tw[f"S_{name}"].max(1)[gold] < -20
    for w in (0.25, 0.5, 0.75, 1.0):
        dd = official(S7 + w * zrow(S), gold) - b
        print(f"  {name:<6} w={w}: {np.mean([dd[ng == n].mean() for n in (1, 2, 3, 5)]):+.4f}｜" + " ".join(f"{dd[ng == n].mean():+.4f}" for n in (1, 2, 3, 5))
              + f"｜{np.mean([dd[clean & (ng == n)].mean() for n in (1, 2, 3, 5)]):+.4f}")

# ---------- 正式題目的 HD 分數矩陣 ----------
os.makedirs(os.path.join(OUT, "hd_term_test2"), exist_ok=True)
for sp in ("public", "private"):
    T = os.path.join(B, "tests_v2", "x", "tests")
    g, qh, p0 = read_tests(os.path.join(T, f"player_identification_candidates2_{sp}.csv"), os.path.join(T, f"player_identification_test2_{sp}.csv"))
    z = np.load(os.path.join(B, "v2run", "v7score_test2", f"scores_2_{sp}.npz"))
    qids, cids = [str(x) for x in z["question_ids"]], [str(x) for x in z["candidate_ids"]]
    S = score([qh[q] for q in qids], g.loc[cids, "sum"].to_numpy(), g.loc[cids, "count"].to_numpy(), p0, 1.0)
    np.savez(os.path.join(OUT, "hd_term_test2", f"scores_2_{sp}.npz"), scores=S, question_ids=z["question_ids"], candidate_ids=z["candidate_ids"])
    S7 = z["scores"].astype(float)
    new = S7 + 0.5 * zrow(S)
    print(f"正式 {sp}：HD=1 比例 {p0:.3f}；加 0.5·zrow(HD) 後第一名改變 {np.mean(new.argmax(1) != S7.argmax(1)):.3f}")
