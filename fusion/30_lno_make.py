"""實驗 30：「留 n 盤自測」（leave-n-out）——在正式分布上、有答案地重建 v7 的全部七個成分。
每位候選人的 10 盤裡抽 n 盤當題目（n = 1／2／3／5），**其他候選人照舊用全部 10 盤**，正解候選人用剩下的 10−n 盤。
比上一版自測（登錄 5 盤）更接近正式的條件；只用候選人自己的棋（標籤公開），完全不用題目答案。
每位候選人出 9 題（1 盤 ×4、2 盤 ×2、3 盤 ×2、5 盤 ×1）→ 每個池約 5,400 題。
成分：hab（習慣 new）、seq、res、ply、ph、rw（v5d 的 PLDA 模型）、mv（可學習池化 D 的 cosine）；每個都照正式的算法、每題 zrow。
用法：30_lno_make.py pub2|priv2|v3   → %AICUP_DATA%\\fable\\lno\\<pool>.npz"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib2 import B, MODELS, NV, OUT, V5, nrm, zrow  # noqa: E402
import habits as H  # noqa: E402

name = sys.argv[1]
SRC = {"pub2": (B + r"\tests_v2\x\tests\player_identification_candidates2_public.csv", "test2", "official"),
       "priv2": (B + r"\tests_v2\x\tests\player_identification_candidates2_private.csv", "test2", "official"),
       "v3": (B + r"\bench\v3_8001\player_identification_candidates_val.csv", "v3", "v3")}
csv, tag, bgtag = SRC[name]
PLAN = [1, 1, 1, 1, 2, 2, 3, 3, 5]
rng = np.random.default_rng(20261116)
cand = pd.read_csv(csv, dtype=str, keep_default_na=False)
cids = sorted(cand["player_id"].unique())
C = len(cids)
ci = {c: i for i, c in enumerate(cids)}
rows_of = {c: g.index.to_numpy() for c, g in cand.groupby("player_id", sort=False)}   # CSV 列號，照原順序
gcand = np.array([ci[c] for c in cand["player_id"]])                                  # 每盤屬於哪位候選人
# 題目：每題 = (候選人, 留出的 CSV 列號)
Qc, QH = [], []
for c in cids:
    r = rows_of[c]
    for n in PLAN:
        Qc.append(ci[c])
        QH.append(rng.choice(r, n, replace=False))
Qc = np.array(Qc)
Qn = np.array([len(h) for h in QH])
Q = len(Qc)
print(f"[{name}] 候選 {C} 人 × {len(cand) // C} 盤；題目 {Q}：{dict(zip(*np.unique(Qn, return_counts=True)))}", flush=True)
comps = {}

# ---------- 嵌入類成分：把 npz 的候選列對到 CSV 列 ----------


def align(z):
    own, kind = z["owner"], z["kind"]
    idx = np.zeros(len(cand), np.int64)
    for c in cids:
        r = np.where((own == c) & (kind == "cand"))[0]
        assert len(r) == len(rows_of[c])
        idx[rows_of[c]] = r                       # 兩邊都是原 CSV 順序
    return idx


def sums(Y, ok):
    """Y (G,k)、ok (G,) → 候選人的和與盤數、每題留出盤的和與盤數。"""
    Yo = Y * ok[:, None]
    sc = np.zeros((C, Y.shape[1]))
    np.add.at(sc, gcand, Yo)
    nc = np.bincount(gcand, weights=ok.astype(float), minlength=C)
    sq = np.stack([Yo[h].sum(0) for h in QH])
    nq = np.array([ok[h].sum() for h in QH], float)
    return sc, nc, sq, nq


def q_fn(n, zbar, psi):
    """n (Q,)、zbar (Q,k) → (Q,)；跟 tools\\plda.py 的 Q(n, z̄) 同一個式子。"""
    return n ** 2 * ((psi[None, :] / (1 + n[:, None] * psi[None, :])) * zbar ** 2).sum(-1)


def plda_lno(model, X, ok=None):
    Y = model.transform(X)
    ok = np.ones(len(Y), bool) if ok is None else ok
    sc, nc, sq, nq = sums(Y, ok)
    E = sc / np.maximum(nc, 1)[:, None]
    T = sq / np.maximum(nq, 1)[:, None]
    S = np.concatenate([model.score(E, nc, T[s:s + 200], nq[s:s + 200]) for s in range(0, Q, 200)])
    S[:, nc == 0] = 0
    # 正解候選人：用剩下的盤
    ne = nc[Qc] - nq
    Er = (sc[Qc] - sq) / np.maximum(ne, 1)[:, None]
    psi = model.psi
    nb = ne + nq
    zb = (ne[:, None] * Er + nq[:, None] * T) / np.maximum(nb, 1)[:, None]
    d = 0.5 * (q_fn(nb, zb, psi) - q_fn(ne, Er, psi) - q_fn(nq, T, psi))
    d[ne == 0] = 0
    # 抽查：跟 PLDA.score 直接算的一樣
    for qi in (0, Q // 2, Q - 1):
        if ne[qi] > 0 and nq[qi] > 0:
            ref = model.score(Er[qi:qi + 1], ne[qi:qi + 1], T[qi:qi + 1], nq[qi:qi + 1])[0, 0]
            assert abs(ref - d[qi]) < 1e-6 * max(1.0, abs(ref)), (ref, d[qi])
    S[np.arange(Q), Qc] = d
    S[nq == 0] = 0
    return S


def cos_lno(V):
    sc, nc, sq, nq = sums(V, np.ones(len(V), bool))
    S = nrm(sq) @ nrm(sc).T
    S[np.arange(Q), Qc] = (nrm(sq) * nrm(sc[Qc] - sq)).sum(1)
    return S


models = pickle.load(open(MODELS, "rb"))
zk = np.load(os.path.join(NV, f"kata2_{tag}.npz"))
ik = align(zk)
zk_c = {k: zk[k][ik] for k in ("resid", "played", "cnt", "resid_w")}
ph = {}
for f in ("resid", "played"):
    comps["res" if f == "resid" else "ply"] = zrow(plda_lno(models[("all", f)], V5.vec(zk_c, f)))
    ph[f] = sum(zrow(plda_lno(models[(k, f)], V5.vec(zk_c, f, (k,)), zk_c["cnt"][:, k] > 0)) for k in range(3))
comps["ph"] = zrow(ph["resid"]) + zrow(ph["played"])
comps["rw"] = zrow(plda_lno(models[("rw",)], nrm(zk_c["resid_w"].astype(np.float32))))
zs = np.load(os.path.join(NV, f"seq_{tag}.npz"))
i_s = align(zs)
comps["seq"] = zrow(cos_lno(nrm(np.concatenate([nrm(zs[k][i_s].astype(np.float32)) for k in ("full", "crop", "open")], 1))))
for mname in ("mvD", "mvA", "mvB"):
    path = os.path.join(NV, f"{mname}_{tag}.npz")
    if os.path.exists(path):
        zm = np.load(path)
        comps["mv" if mname == "mvD" else mname] = zrow(cos_lno(nrm(zm["emb"][align(zm)].astype(np.float32))))
print("  嵌入類成分完成", flush=True)

# ---------- 習慣（照 tools\habits.py 的 feature_scores；NEW_FORMAT 權重）----------
names = list(H.NEW_FORMAT)
g_cnt, g_tot = pickle.load(open(os.path.join(OUT, f"habit_bg_{bgtag}.pkl"), "rb"))
from collections import Counter  # noqa: E402

tk, tn = [], []          # 每盤：{習慣: Counter}、{習慣: 分母增量}
for s, me in zip(cand["sgf_content"], cand["color"]):
    f = H.feats(s, names, me)
    tk.append({n: Counter(set(t) if n in H.SET_FEATS else t) for n, t in f.items()})
    tn.append({n: (1 if n in H.SET_FEATS else len(t)) for n, t in f.items()})
c_cnt = {n: {} for n in names}
c_tot = {n: np.zeros(C) for n in names}
for g, j in enumerate(gcand):
    for n in names:
        for t, k in tk[g][n].items():
            c_cnt[n].setdefault(t, np.zeros(C))[j] += k
        c_tot[n][j] += tn[g][n]
zero = np.zeros(C)
vcache = {}


def pg_of(n, t):
    return (g_cnt[n].get(t, 0) + 0.5) / g_tot[n]


def vec_t(n, t):
    if (n, t) not in vcache:
        pg = pg_of(n, t)
        vcache[(n, t)] = np.log(c_cnt[n].get(t, zero) + H.ALPHA[n] * pg) - np.log(pg)
    return vcache[(n, t)]


G = len(cand)
SG = np.zeros((G, C))                      # 每盤當一盤題目、對「用全部 10 盤」的每位候選人
for g in range(G):
    for n in names:
        w = H.NEW_FORMAT[n]
        K = 0
        for t, k in tk[g][n].items():
            SG[g] += w * k * vec_t(n, t)
            K += k
        SG[g] -= w * K * np.log(c_tot[n] + H.ALPHA[n])
    if (g + 1) % 2000 == 0:
        print(f"  習慣 {g + 1}/{G}", flush=True)
Sh = np.stack([SG[h].sum(0) for h in QH])
for qi, (c0, h) in enumerate(zip(Qc, QH)):  # 正解候選人：扣掉留出盤的計數
    tot = 0.0
    for n in names:
        w, a = H.NEW_FORMAT[n], H.ALPHA[n]
        held = Counter()
        for g in h:
            held.update(tk[g][n])
        den = c_tot[n][c0] - sum(tn[g][n] for g in h)
        for t, k in held.items():
            pg = pg_of(n, t)
            tot += w * k * (np.log(c_cnt[n][t][c0] - k + a * pg) - np.log(den + a) - np.log(pg))
    Sh[qi, c0] = tot
comps["hab"] = zrow(Sh)

# ---------- 抽查：跟 habits.feature_scores 逐題比 ----------
for qi in rng.choice(Q, 2, replace=False):
    keep = np.ones(G, bool)
    keep[QH[qi]] = False
    row = {"question_id": "x", "num_games": str(len(QH[qi]))}
    for j, g in enumerate(QH[qi]):
        row[f"sgf_{j + 1}"], row[f"color_{j + 1}"] = cand["sgf_content"][g], cand["color"][g]
    S, _, cc = H.feature_scores(cand[keep], pd.DataFrame([row]), (g_cnt, g_tot), names)
    ref = H.combine(S, H.NEW_FORMAT)[0]
    assert cc == cids
    # 其他候選人在 feature_scores 裡也是全部 10 盤 → 整列都應該一樣
    print(f"  抽查題 {qi}（{len(QH[qi])} 盤）：跟 habits.py 最大差 {np.abs(ref - Sh[qi]).max():.2e}", flush=True)

os.makedirs(os.path.join(OUT, "lno"), exist_ok=True)
np.savez_compressed(os.path.join(OUT, "lno", f"{name}.npz"), gold=Qc, ng=Qn, grp=np.array([c % 3 for c in Qc]),
                    **{k: v.astype(np.float32) for k, v in comps.items()})
from flib import official  # noqa: E402

for k, v in comps.items():
    s = official(v, Qc)
    print(f"  {k:<5} 混合 {np.mean([s[Qn == n].mean() for n in (1, 2, 3, 5)]):.4f} |" + " ".join(f"{n}盤 {s[Qn == n].mean():.3f}" for n in (1, 2, 3, 5)), flush=True)
