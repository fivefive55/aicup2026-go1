"""實驗 61：正式候選池的「分身」（看起來是同一個人的候選人配對）——性質與代價。只看候選棋譜；自測題庫只用候選人自己的棋。
A. 訓練資料裡同一個 player_id 會不會跨段位。
B. 以「10 盤對 10 盤 PLDA 似然比 > 門檻」連邊，看連通分量的大小分布（v3／public／private）。
C. 留 n 盤自測：正解有分身 vs 沒分身的題目分數；答錯時第一名是不是正解的分身。
D. 正式題目（v7 分數，不用答案）：第一名與第二名是分身的題目比例。
E. 印幾組最明顯的配對的每盤摘要，看兩個編號差在哪。
輸出 fable\\61_twins.npz：每個池的似然比矩陣 S（候選人依編號排序）。"""
import collections
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import B, OUT, kata_vec, official  # noqa: E402
from flib2 import MODELS  # noqa: E402
from flib3 import KEYS, W7, load_lno  # noqa: E402

NV = os.path.join(B, "nv15")
models = pickle.load(open(MODELS, "rb"))
tt = pickle.load(open(os.path.join(OUT, "train_table.pkl"), "rb"))
pcol = "player" if "player" in tt.columns else "player_id"
nr = tt.groupby(pcol)["rank"].nunique()
print("== A. 訓練資料：每個 player_id 出現在幾個段位 ==", dict(nr.value_counts().sort_index()))
rank_of = dict(tt.drop_duplicates(pcol)[[pcol, "rank"]].itertuples(index=False, name=None))
del tt


def groups(z, pred):
    kind, owner = z["kind"].astype(str), z["owner"].astype(str)
    by = {}
    for i in np.where(kind == "cand")[0]:
        if pred(owner[i]):
            by.setdefault(owner[i], []).append(i)
    ks = sorted(k for k, v in by.items() if len(v) == 10)
    return ks, [np.array(by[k]) for k in ks]


def llr_matrix(z, gs):
    S = 0
    for key in ("resid", "played"):
        m = models[("all", key)]
        Y = m.transform(kata_vec(z, key))
        E = np.stack([Y[g].mean(0) for g in gs])
        n = np.full(len(gs), 10)
        S = S + np.concatenate([m.score(E, n, E[s:s + 100], n[s:s + 100]) for s in range(0, len(E), 100)])
    S = (S + S.T) / 2
    np.fill_diagonal(S, -1e9)
    return S


def components(A):
    n = len(A)
    lab = -np.ones(n, int)
    c = 0
    for i in range(n):
        if lab[i] >= 0:
            continue
        st = [i]
        lab[i] = c
        while st:
            u = st.pop()
            for v in np.where(A[u])[0]:
                if lab[v] < 0:
                    lab[v] = c
                    st.append(v)
        c += 1
    return lab


zt, zv = np.load(os.path.join(NV, "kata2_test2.npz")), np.load(os.path.join(NV, "kata2_v3.npz"))
pools = {"v3": (zv, lambda o: True), "pub2": (zt, lambda o: o.startswith("pub2")), "priv2": (zt, lambda o: not o.startswith("pub2"))}
SM, KS, GS = {}, {}, {}
print("\n== B. 連通分量（邊 = 似然比 > 門檻）==")
for name, (z, pred) in pools.items():
    ks, gs = groups(z, pred)
    S = llr_matrix(z, gs)
    SM[name], KS[name], GS[name] = S, ks, gs
    for th in (-10, 0, 20):
        lab = components(S > th)
        sz = np.bincount(lab)
        h = collections.Counter(sz[sz > 1].tolist())
        print(f"  {name:<6} 門檻 {th:>4}：有鄰居的候選人 {int((sz[lab] > 1).sum()):4d} 位；分量大小分布 " + " ".join(f"{k}人×{v}" for k, v in sorted(h.items())))
np.savez_compressed(os.path.join(OUT, "61_twins.npz"), **{f"S_{k}": v.astype(np.float32) for k, v in SM.items()}, **{f"ids_{k}": np.array(v) for k, v in KS.items()})

print("\n== C. 留 n 盤自測（v7 權重）：依「正解與最像的另一位候選人的似然比 mx」分組 ==")
w7 = np.array([W7[k] for k in KEYS], np.float32)
for name in ("v3", "pub2", "priv2"):
    L = load_lno(name)
    S7 = (np.stack([L[k] for k in KEYS], -1) @ w7).astype(np.float64)
    gold, ng = L["gold"], L["ng"]
    Sp = SM[name]
    assert S7.shape[1] == len(Sp), (S7.shape, Sp.shape)
    mx, nn = Sp.max(1), Sp.argmax(1)
    sc = official(S7, gold)
    top = S7.argmax(1)
    bins = [(-1e9, -20, "mx<-20（沒有分身）"), (-20, 0, "-20≤mx<0"), (0, 1e9, "mx≥0（有分身）")]
    print(f"  [{name}] 候選人數：" + "  ".join(f"{lab} {int(((mx >= lo) & (mx < hi)).sum())}" for lo, hi, lab in bins))
    for n in (1, 2, 3, 5):
        m = ng == n
        line = f"     {n} 盤：全部 {sc[m].mean():.3f}"
        for lo, hi, lab in bins:
            mm = m & (mx[gold] >= lo) & (mx[gold] < hi)
            wrong = mm & (top != gold)
            tw = (top[wrong] == nn[gold[wrong]]).mean() if wrong.any() else float("nan")
            line += f" | {lab}：{sc[mm].mean():.3f}（{int(mm.sum())} 題；錯 {wrong.sum() / max(mm.sum(), 1):.3f}，其中第一名是最像的那位 {tw:.2f}）"
        print(line)
    mm = mx[gold] < -20
    print(f"     只算「沒有分身」的正解：混合 {np.mean([sc[mm & (ng == n)].mean() for n in (1, 2, 3, 5)]):.4f}；全部：{np.mean([sc[ng == n].mean() for n in (1, 2, 3, 5)]):.4f}")

print("\n== D. 正式題目（v7 分數；不用答案）：第一名與第二名是不是分身 ==")
for sp, name in (("public", "pub2"), ("private", "priv2")):
    z = np.load(os.path.join(B, "v2run", "v7score_test2", f"scores_2_{sp}.npz"))
    cids = [str(x) for x in z["candidate_ids"]]
    qids = [str(x) for x in z["question_ids"]]
    t = pd.read_csv(os.path.join(B, "tests_v2", "x", "tests", f"player_identification_test2_{sp}.csv"), dtype=str, keep_default_na=False, usecols=["question_id", "num_games"]).set_index("question_id")
    ng = t.loc[qids, "num_games"].astype(int).to_numpy()
    ix = [KS[name].index(c) for c in cids]
    Sp = SM[name][np.ix_(ix, ix)]
    S = z["scores"].astype(float)
    o = np.argsort(-S, 1)
    t1, t2 = o[:, 0], o[:, 1]
    pair = Sp[t1, t2]
    mx1 = Sp.max(1)[t1]
    print(f"  [{sp}] " + " | ".join(f"{n} 盤：第一、二名互為分身（似然比>0）{np.mean(pair[ng == n] > 0):.3f}，>-20 {np.mean(pair[ng == n] > -20):.3f}；第一名有分身（mx>0）{np.mean(mx1[ng == n] > 0):.3f}" for n in (1, 2, 3, 5)))

print("\n== E. 最明顯的配對：兩個編號的每盤摘要 ==")
HDre = re.compile(r"HD\[(\d+)\]")
MV = re.compile(r";([BW])\[([a-s]{0,2})\]")
for sp, name in (("public", "pub2"), ("private", "priv2")):
    c = pd.read_csv(os.path.join(B, "tests_v2", "x", "tests", f"player_identification_candidates2_{sp}.csv"), dtype=str, keep_default_na=False)
    by = {k: v for k, v in c.groupby("player_id")}
    z = zt
    g = z["mv_game"].astype(np.int64)
    G = len(z["owner"])
    n = np.bincount(g, minlength=G).astype(float)
    lp = np.bincount(g, z["mv_logp"].astype(np.float64), G) / np.maximum(n, 1)
    t1r = np.bincount(g, (z["mv_rank"] == 0).astype(np.float64), G) / np.maximum(n, 1)
    Sp, ks, gs = SM[name], KS[name], GS[name]
    iu = np.triu_indices(len(ks), 1)
    order = np.argsort(-Sp[iu])[:8]
    for r in order:
        a, b = iu[0][r], iu[1][r]
        second = max(np.sort(Sp[a])[-2], np.sort(Sp[b])[-2])
        print(f"  {ks[a]} ↔ {ks[b]}  似然比 {Sp[a, b]:.1f}（兩人各自的次高 {second:.1f}）")
        for x in (a, b):
            d = by[ks[x]]
            hd = [int(HDre.search(s).group(1)) if HDre.search(s) else -1 for s in d["sgf_content"]]
            ln = [len(MV.findall(s)) for s in d["sgf_content"]]
            first = collections.Counter("".join(m[1] for m in MV.findall(s)[:2]) for s in d["sgf_content"]).most_common(3)
            print(f"      {ks[x]}：執黑 {int((d['color'].str.upper().str[0] == 'B').sum())}/10  HD=1 {sum(h == 1 for h in hd)}/10  手數中位 {int(np.median(ln))}"
                  f"  logp {lp[gs[x]].mean():.3f}  第一選擇率 {t1r[gs[x]].mean():.3f}  前兩手最常見 {first}  game_id 例 {d['game_id'].iloc[0]}")
