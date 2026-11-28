"""實驗 64：訓練資料裡的「分身」（同一個人有兩個 player_id）有多少？段位關係是什麼？
訓練玩家 5,416 人（每人 16 盤的 KataGo 向量）＋ v3 池 598 人（10 盤候選棋譜）。每人隨機取 10 盤，跟實驗 60／61 一樣算 10 對 10 的 PLDA 似然比。
輸出 fable\\64_train_twins.csv（似然比 > 0 的配對），給重新訓練時合併或剔除用。"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib import B, OUT, kata_vec  # noqa: E402
from flib2 import MODELS, TRAIN  # noqa: E402

NV = os.path.join(B, "nv15")
models = pickle.load(open(MODELS, "rb"))
tt = pickle.load(open(os.path.join(OUT, "train_table.pkl"), "rb"))
pcol = "player" if "player" in tt.columns else "player_id"
rank_of = dict(tt.drop_duplicates(pcol)[[pcol, "rank"]].itertuples(index=False, name=None))
ngames = tt.groupby(pcol).size().to_dict()
del tt
ORDER = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]      # 由弱到強（實驗 58：A–D 的 log p 比 1D 低，D 最低）
rng = np.random.default_rng(0)
ids, E = [], {"resid": [], "played": []}
for f in TRAIN + [os.path.join(NV, "kata2_v3.npz")]:
    z = np.load(f)
    owner, kind = z["owner"].astype(str), z["kind"].astype(str)
    Y = {k: models[("all", k)].transform(kata_vec(z, k)) for k in E}
    ok = z["cnt"].sum(1) > 0
    by = {}
    for i in np.where(np.isin(kind, ["train", "cand"]) & ok)[0]:
        by.setdefault(owner[i], []).append(i)
    for o, ii in by.items():
        if len(ii) < 10 or o in ids:
            continue
        ii = rng.permutation(ii)[:10]
        ids.append(o)
        for k in E:
            E[k].append(Y[k][ii].mean(0))
N = len(ids)
n10 = np.full(N, 10)
S = 0
for k in E:
    X = np.stack(E[k])
    m = models[("all", k)]
    S = S + np.concatenate([m.score(X, n10, X[s:s + 200], n10[s:s + 200]) for s in range(0, N, 200)])
S = (S + S.T) / 2
np.fill_diagonal(S, -1e9)
mx = S.max(1)
print(f"玩家 {N} 人（訓練 + v3 池）；每人取 10 盤")
print("每人「最像的另一位」似然比 50/90/95/99 百分位：", " ".join(f"{v:.1f}" for v in np.percentile(mx, [50, 90, 95, 99])), f" 最大 {mx.max():.1f}")
iu = np.triu_indices(N, 1)
for th in (-10, 0, 20, 40):
    sel = S[iu] > th
    a, b = iu[0][sel], iu[1][sel]
    ra = np.array([ORDER.index(rank_of[ids[i]]) if ids[i] in rank_of else -1 for i in a])
    rb = np.array([ORDER.index(rank_of[ids[i]]) if ids[i] in rank_of else -1 for i in b])
    d = np.abs(ra - rb)[(ra >= 0) & (rb >= 0)]
    involved = len(set(a.tolist()) | set(b.tolist()))
    print(f"  似然比 > {th:>3}：{int(sel.sum()):5d} 對，牽涉 {involved} 人（{involved / N:.3f}）；段位差 0／1／2／≥3 的比例 "
          + "／".join(f"{np.mean(d == k):.2f}" for k in (0, 1, 2)) + f"／{np.mean(d >= 3):.2f}（隨機配對約 0.10／0.18／0.16／0.56）")
sel = S[iu] > 0
rows = [(ids[i], ids[j], round(float(S[i, j]), 1), rank_of.get(ids[i], "?"), rank_of.get(ids[j], "?"), ngames.get(ids[i], 0), ngames.get(ids[j], 0))
        for i, j in zip(iu[0][sel], iu[1][sel])]
df = pd.DataFrame(rows, columns=["player_a", "player_b", "llr", "rank_a", "rank_b", "games_a", "games_b"]).sort_values("llr", ascending=False)
df.to_csv(os.path.join(OUT, "64_train_twins.csv"), index=False)
print(f"輸出 {len(df)} 對 → fable\\64_train_twins.csv；前 12 對：")
print(df.head(12).to_string(index=False))
# 各段位的分身比例、強度
t = pd.Series([rank_of.get(i, "?") for i in ids])
has = pd.Series(mx > 0)
print("各段位「有分身（似然比>0）」的比例：", {r: round(float(has[t == r].mean()), 3) for r in ORDER})
