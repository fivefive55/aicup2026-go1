"""認出題目棋／候選棋的對手是哪位訓練玩家（11/20 晚）→ 成分 R（對手段位分布一致度）、成分 O（重複對手）。
只用比賽資料；對到的只是訓練名單編號；β 只用訓練玩家自己的留出盤挑；不用 v3／正式題答案。
輸出 nv15\\OPPID\\{rank,rep}_{v3,pub2,priv2}.npz（112 的 match 格式）。"""
import glob
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go"), r"nv15\OPPID")
RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
EPS = 0.1          # 平滑：事先定，沒有調
t0 = time.time()


def nrm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def softmax(X):
    X = X - X.max(1, keepdims=True)
    np.exp(X, out=X)
    X /= X.sum(1, keepdims=True)
    return X


# ---------- 訓練玩家 ----------
E, own = [], []
for f in sorted(glob.glob(os.path.join(D, "emb_bg*.npz"))):
    z = np.load(f)
    E.append(nrm(z["emb"].astype(np.float32)))
    own.append(np.array([str(x) for x in z["owner"]]))
E, own = np.concatenate(E), np.concatenate(own)
pl, inv = np.unique(own, return_inverse=True)
J = len(pl)
cnt = np.bincount(inv, minlength=J)
print(f"訓練玩家 {J} 人、{len(E):,} 盤；每人盤數 中位 {int(np.median(cnt))}（min {cnt.min()}、max {cnt.max()}）", flush=True)
rk = pd.read_csv(os.path.join(HERE, "train_player_rank.csv"), dtype=str).set_index("player_id").astype(int)
prank = np.array([RANKS.index(rk.columns[np.argmax(rk.loc[p].to_numpy())]) if p in rk.index else -1 for p in pl])
assert (prank >= 0).all()
print("  各段位人數：" + " ".join(f"{RANKS[i]} {int((prank == i).sum())}" for i in range(10)), flush=True)
RK = np.zeros((J, 10), np.float32)
RK[np.arange(J), prank] = 1
# 留出盤：每位 ≥ 12 盤的玩家，隨機留 2 盤
rng = np.random.default_rng(0)
order = np.argsort(inv, kind="stable")
starts = np.concatenate([[0], np.cumsum(cnt)])
ho = np.zeros(len(E), bool)
for j in np.where(cnt >= 12)[0]:
    ho[rng.choice(order[starts[j]:starts[j + 1]], 2, replace=False)] = True
S1 = np.zeros((J, E.shape[1]), np.float64)
np.add.at(S1, inv[~ho], E[~ho])
MUt = nrm(S1).astype(np.float32)                 # 留出後的代表向量（挑 β、量分布用）
S2 = S1.copy()
np.add.at(S2, inv[ho], E[ho])
MU = nrm(S2).astype(np.float32)                  # 全部盤的代表向量（打分用）
hi = np.where(ho)[0]
hi = hi[rng.permutation(len(hi))[:6000]]
Ch = E[hi] @ MUt.T
g = inv[hi]
ar = np.arange(len(hi))
own_cos = Ch[ar, g].copy()
in_max = Ch.max(1)
top1 = np.mean(Ch.argmax(1) == g)
Co = Ch.copy()
Co[ar, g] = -9
out_max = Co.max(1)
best = None
for beta in (10, 15, 20, 30, 40, 60, 80):
    X = beta * Ch.astype(np.float64)
    X = X - X.max(1, keepdims=True)
    ll = np.mean(X[ar, g] - np.log(np.exp(X).sum(1)))
    print(f"  β {beta}：留出盤對 {J} 人的對數似然 {ll:.3f}", flush=True)
    if best is None or ll > best[0]:
        best = (ll, beta)
BETA = best[1]
print(f"採用 β = {BETA}；留出盤 {len(hi)} 盤：認出自己（第一名）{top1:.3f}；對自己代表向量的 cos 中位 {np.median(own_cos):.3f}；"
      f"最大 cos 中位：名單內 {np.median(in_max):.3f}、把自己拿掉（名單外的對照）{np.median(out_max):.3f}", flush=True)
bins = np.linspace(0, 1, 41)
h_in, h_out = np.histogram(in_max, bins)[0] / len(in_max), np.histogram(out_max, bins)[0] / len(out_max)


def mix(x):
    h = np.histogram(x, bins)[0] / len(x)
    d = h_in - h_out
    return float(np.clip(((h - h_out) * d).sum() / (d * d).sum(), -1, 2))


# 名單外對照的第二種：最大後驗機率
def maxpost(C):
    return softmax(BETA * C.astype(np.float64)).max(1)


mp_in, mp_out = maxpost(Ch), maxpost(np.where(Co < -1, -1.0, Co))
print(f"  最大後驗機率 > 0.5 的比例：名單內 {np.mean(mp_in > 0.5):.3f}、名單外對照 {np.mean(mp_out > 0.5):.3f}；cos 最大值 > 0.6：{np.mean(in_max > 0.6):.3f}／{np.mean(out_max > 0.6):.3f}", flush=True)
del Ch, Co

# ---------- 三個池 ----------
FILES = {"v3": ("mvF10opp_v3.npz", None, os.path.join(os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go"), r"bench\v3_8001\player_identification_test_val.csv")),
         "pub2": ("mvF10opp_test2.npz", "pub2_", os.path.join(os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go"), r"tests_v2\x\tests\player_identification_test2_public.csv")),
         "priv2": ("mvF10opp_test2.npz", "priv2_", os.path.join(os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go"), r"tests_v2\x\tests\player_identification_test2_private.csv"))}
for name, (f, pre, qf) in FILES.items():
    z = np.load(os.path.join(D, f))
    o, kind = np.array([str(x) for x in z["owner"]]), np.array([str(x) for x in z["kind"]])
    m = np.ones(len(o), bool) if pre is None else np.array([x.startswith(pre) for x in o])
    Eg = nrm(z["emb"].astype(np.float32))
    cids = sorted(set(o[m & (kind == "cand")]))
    qids = pd.read_csv(qf, dtype=str, usecols=["question_id"]).question_id.tolist()
    ci = np.stack([np.where(m & (kind == "cand") & (o == c))[0] for c in cids])          # C×10，CSV 順序
    qi = [np.where(m & (kind == "query") & (o == q))[0] for q in qids]
    C = len(cids)
    # 認出比例（用留出版代表向量，跟對照同一把尺）
    for lab, rows in (("候選棋的對手", ci.ravel()), ("題目棋的對手", np.concatenate(qi))):
        Ct = Eg[rows] @ MUt.T
        mx = Ct.max(1)
        mp = maxpost(Ct)
        print(f"[{name}] {lab} {len(rows)} 盤：最大 cos 中位 {np.median(mx):.3f}（名單內 {np.median(in_max):.3f}／名單外 {np.median(out_max):.3f}）；混合比例估計（像名單內的比例）{mix(mx):.3f}；"
              f"最大後驗 > 0.5：{np.mean(mp > 0.5):.3f}（名單內 {np.mean(mp_in > 0.5):.3f}／名單外 {np.mean(mp_out > 0.5):.3f}）；cos > 0.6：{np.mean(mx > 0.6):.3f}", flush=True)
        del Ct
    Qc = softmax(BETA * (Eg[ci.ravel()] @ MU.T).astype(np.float64)).astype(np.float32).reshape(C, 10, J)
    Qq = np.stack([softmax(BETA * (Eg[r] @ MU.T).astype(np.float64)).mean(0) for r in qi]).astype(np.float32)
    # 同一位候選人的 10 盤裡，對手第一名重複的情形
    a1 = Qc.argmax(2)
    conf = Qc.max(2) > 0.5
    rep = np.mean([len(set(a1[i][conf[i]])) < conf[i].sum() for i in range(C)])
    print(f"   每位候選人 10 盤裡「有把握的對手（後驗 > 0.5）」平均 {conf.sum(1).mean():.2f} 盤；其中有重複同一位訓練玩家的候選人比例 {rep:.3f}", flush=True)
    pi = Qc.reshape(-1, J).mean(0).astype(np.float64)
    pi = (pi + 1e-6) / (pi + 1e-6).sum()
    T = Qc.sum(1).astype(np.float64)

    def sm(Q):                                   # 跟池的平均分布混合
        return (1 - EPS) * Q + EPS * pi[None, :]

    def lr(Qa, Qb):                              # log Σ_j Qa(j)·Qb(j)/π(j)
        return np.log((sm(Qa) / pi[None, :]) @ sm(Qb).T + 1e-12)

    out = {"rep": [lr(Qq.astype(np.float64), T / 10)]}
    out["rep"].append(np.stack([lr(Qc[:, j].astype(np.float64), (T - Qc[:, j]) / 9) for j in range(10)]))
    out["rep"].append(np.stack([lr((Qc[:, 2 * k].astype(np.float64) + Qc[:, 2 * k + 1]) / 2, (T - Qc[:, 2 * k] - Qc[:, 2 * k + 1]) / 8) for k in range(5)]))
    # R：對手段位分布
    Rc = Qc.reshape(-1, J) @ RK
    Rc = Rc.reshape(C, 10, 10).astype(np.float64)
    Rq = (Qq @ RK).astype(np.float64)
    pr = Rc.reshape(-1, 10).mean(0)
    TR = Rc.sum(1)

    def lrr(Ra, Rb):
        return np.log(((1 - EPS) * Ra + EPS * pr) / pr @ ((1 - EPS) * Rb + EPS * pr).T + 1e-12)

    out["rank"] = [lrr(Rq, TR / 10), np.stack([lrr(Rc[:, j], (TR - Rc[:, j]) / 9) for j in range(10)]),
                   np.stack([lrr((Rc[:, 2 * k] + Rc[:, 2 * k + 1]) / 2, (TR - Rc[:, 2 * k] - Rc[:, 2 * k + 1]) / 8) for k in range(5)])]
    print(f"   池內對手段位分布（訓練名單的段位）：" + " ".join(f"{RANKS[i]} {pr[i]:.2f}" for i in range(10)), flush=True)
    ar = np.arange(C)
    for k, v in out.items():
        np.savez_compressed(os.path.join(D, f"{k}_{name}.npz"), question_ids=np.array(qids), candidate_ids=np.array(cids), S=v[0].astype(np.float32), lno1=v[1].astype(np.float32), lno2=v[2].astype(np.float32))
        print(f"   {k}：留一盤正解排第一 {np.mean(v[1].argmax(-1) == ar[None]):.4f}、留兩盤 {np.mean(v[2].argmax(-1) == ar[None]):.4f}（亂猜 {1 / C:.4f}）", flush=True)
    np.savez_compressed(os.path.join(HERE, f"oid_rank_{name}.npz"), candidate_ids=np.array(cids), Rc=Rc.astype(np.float32), Rq=Rq.astype(np.float32), question_ids=np.array(qids))
    del Qc, Qq
print(f"完成 {time.time() - t0:.0f}s")
