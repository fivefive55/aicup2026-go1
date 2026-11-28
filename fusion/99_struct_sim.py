"""實驗 99（任務 10 第 2 項）：v3 與原本的自測都沒有「出題結構＋結構重排」這一層。這裡在正式候選池的留 n 盤題庫上模擬正式題：
每次抽 400 題（2／3／5 盤題各 100、正解互不重複；1 盤題 100、正解不是 3 盤題玩家、可重複 = NO3i；另外也做 1 盤題不重複 = NO3），
照 rerank_structure_v2 的算法重排（rho 0.3、tau1 0.424、TEMP 0.06），比較各組權重「重排前」與「重排後」的官方分數。
八個成分用公平版（conf10.load_all）。同時算 98 的 C 段那幾個不需要答案的指標，看它們跟真實分數的關係。
    python 99_struct_sim.py [mv，預設 mvF10] [R，預設 40]"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import conf8  # noqa: E402
import conf10  # noqa: E402
from conf8 import official  # noqa: E402

spec = __import__("importlib.util").util.spec_from_file_location("w98", os.path.join(HERE, "98_v17_why.py"))
w98 = __import__("importlib.util").util.module_from_spec(spec)
spec.loader.exec_module(w98)
W16, W17, CH, best_tau, cap_sinkhorn, structure_stats = w98.W16, w98.W17, w98.CH, w98.best_tau, w98.cap_sinkhorn, w98.structure_stats

SIZES = (1, 2, 3, 5)
TAU1, RHO = 0.424, 0.3


class Bank:
    def __init__(self, gold, ng):
        self.gold, self.ng = gold, ng
        self.by = {n: {} for n in SIZES}
        for q in range(len(gold)):
            self.by[ng[q]].setdefault(gold[q], []).append(q)

    def draw(self, H, rng, per=100):
        used, sets, out = set(), {}, {}
        for n in (5, 3, 2):
            pl = [g for g in rng.permutation(list(self.by[n])) if g not in used][:per]
            used |= set(pl)
            sets[n] = set(pl)
            out[n] = np.array([rng.choice(self.by[n][g]) for g in pl])
        one = self.by[1]
        allq = np.concatenate(list(one.values()))
        if H == "NO3":
            out[1] = np.array([rng.choice(one[g]) for g in [g for g in rng.permutation(list(one)) if g not in sets[3]][:per]])
        else:
            ok = allq[~np.isin(self.gold[allq], list(sets[3]))]
            out[1] = rng.permutation(ok)[:per]
        return np.concatenate([out[n] for n in SIZES])


def rerank(S, ng):
    """回傳（重排後的分數, 不需要答案的指標 dict）；Sinkhorn 只做一次。"""
    out = np.zeros_like(S)
    m = np.isin(ng, (2, 3, 5))
    top1 = S.argmax(1)
    L = cap_sinkhorn(S[m])
    out[m] = L
    P = np.exp(L)
    m3 = np.clip(P[ng[m] == 3].sum(0), 0, 1)
    out[ng == 1] = S[ng == 1] + np.log(1 - (1 - RHO) * m3)[None, :] / TAU1
    st = {"撞名題數(2/3/5)": int(m.sum() - len(set(top1[m]))), "重排後最大機率": float(P.max(1).mean()), "1盤落在3盤玩家": float(np.mean(m3[top1[ng == 1]] > 0.5))}
    return out, st


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mv = args[0] if args else "mvF10"
    R = int(args[1]) if len(args) > 1 else 40
    POOLS = args[2].split(",") if len(args) > 2 else ["pub2", "priv2", "v3"]
    HS = ("NO3i", "NO3") if "--both" in sys.argv else ("NO3i",)
    D = conf8.load_v3(mv)
    one = D["dev"] & (D["ng"] == 1)
    c = best_tau((D["Z"] @ W16)[one], D["gold"][one]) / best_tau((D["Z"] @ W17)[one], D["gold"][one])

    def mod(w, ch):
        w = w.copy()
        for k, v in ch.items():
            w[k] = v
        return w

    VARS = {"v17": W17 * c, "v17 不校正尺度": W17}
    for lab, ch in CH.items():
        VARS[f"v16＋{lab}"] = mod(W16, ch)
    VARS["v16＋F 3→4"] = mod(W16, {6: 4.0})
    VARS["v16＋F 3→2.5"] = mod(W16, {6: 2.5})
    print(f"mv = {mv}；R = {R}；v17 的尺度校正倍數 {c:.3f}", flush=True)
    allrec = []
    for name in POOLS:
        L = conf10.load_all(name, mv)
        Z, gold, ng = L["Z"], L["gold"], L["ng"]
        bk = Bank(gold, ng)
        S16 = Z @ W16
        b = official(S16, gold)
        print(f"\n===== {name} 題庫（{len(gold)} 題）：v16 權重、公平版、沒有重排，全部題目 " + " ".join(f"{n}盤 {b[ng == n].mean():.4f}" for n in SIZES) + " =====", flush=True)
        SV = {k: Z @ w for k, w in VARS.items()}
        for H in HS:
            rec = {k: [] for k in VARS}
            base = []
            for r in range(R):
                idx = bk.draw(H, np.random.default_rng(900 + r))
                g, n_ = gold[idx], ng[idx]
                s0 = S16[idx]
                x0, st0 = rerank(s0, n_)
                raw0, rr0 = official(s0, g), official(x0, g)
                base.append([raw0.mean(), rr0.mean()] + [rr0[n_ == n].mean() for n in SIZES])
                for k in VARS:
                    s1 = SV[k][idx]
                    x1, st1 = rerank(s1, n_)
                    raw1, rr1 = official(s1, g), official(x1, g)
                    rec[k].append([(raw1 - raw0).mean(), (rr1 - rr0).mean()] + [(rr1 - rr0)[n_ == n].mean() for n in SIZES]
                                  + [(raw1 - raw0)[n_ == n].mean() for n in SIZES]
                                  + [st1["撞名題數(2/3/5)"] - st0["撞名題數(2/3/5)"], st1["重排後最大機率"] - st0["重排後最大機率"], st1["1盤落在3盤玩家"] - st0["1盤落在3盤玩家"]])
            base = np.array(base)
            print(f"-- 1 盤題{'可重複（NO3i，目前相信的結構）' if H == 'NO3i' else '不重複（NO3）'}：v16 重排前 {base[:, 0].mean():.4f} → 重排後 {base[:, 1].mean():.4f}（"
                  + " ".join(f"{n}盤 {base[:, 2 + i].mean():.4f}" for i, n in enumerate(SIZES)) + "）--")
            for k, v in rec.items():
                v = np.array(v)
                sd = lambda x: x.std() / np.sqrt(len(x))  # noqa: E731
                print(f"   {k:<20} 重排前 {v[:, 0].mean():+.4f} ± {sd(v[:, 0]):.4f}｜重排後 {v[:, 1].mean():+.4f} ± {sd(v[:, 1]):.4f}（"
                      + " ".join(f"{n}盤 {v[:, 2 + i].mean():+.4f}" for i, n in enumerate(SIZES)) + "；重排前 "
                      + " ".join(f"{n}盤 {v[:, 6 + i].mean():+.4f}" for i, n in enumerate(SIZES))
                      + f"）｜撞名 {v[:, 10].mean():+.1f}、最大機率 {v[:, 11].mean():+.4f}、1盤落在3盤 {v[:, 12].mean():+.4f}", flush=True)
                if H == "NO3i":
                    allrec.append((name, k, v[:, 1].mean(), v[:, 10].mean(), v[:, 11].mean(), v[:, 12].mean(), v[:, 0].mean()))
    print(f"\n== 不需要答案的指標 對 重排後真實分數差（{'、'.join(POOLS)}，NO3i；每個權重版本一個點）==")
    A = np.array([r[2:] for r in allrec], float)
    for j, lab in ((1, "撞名題數差"), (2, "重排後最大機率差"), (3, "1 盤落在 3 盤玩家差"), (4, "重排前分數差（要答案，對照用）")):
        print(f"   {lab}：跟重排後分數差的相關 {np.corrcoef(A[:, 0], A[:, j])[0, 1]:+.2f}；符號一致 {np.mean(np.sign(A[:, 0]) == np.sign(-A[:, j] if j in (1, 3) else A[:, j])):.2f}（{len(A)} 點）")
