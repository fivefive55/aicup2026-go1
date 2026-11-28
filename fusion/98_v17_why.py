"""實驗 98（任務 10 第 2 項）：v17（融合權重重調）為什麼本機正、Public 負。
v16 權重：hab 1、seq 0.5、res 2、ply 2、ph 1、rw 1、F10 3、HD 0.5（hab 含 cbk）
v17 權重：hab 0.75、seq 0、res 0.75、ply 0.375、ph 1、rw 1.56、F10 3、HD 0.94（cbk×0.75 跟 hab 0.75 合起來就是「含 cbk 的習慣成分 ×0.75」）
  A. v3 真題開發折：v17 對 v16（樣本內）、依盤數；一次改一項（從 v16 加上）與一次還原一項（從 v17 拿掉）。
  B. 公平版自測（乾淨 1、2 盤題，八個成分齊全）：同樣的比較。各成分單獨的分數在 v3 真題與三個自測池的對照。
  C. 正式題（沒有答案）上的「出題結構一致性」：2／3／5 盤題的正解互不重複，所以重排之前第一名撞在同一位候選人身上的題數越少越好；
     1 盤題的正解不是 3 盤題玩家，所以 1 盤題第一名落在「被 3 盤題認領的候選人」的比例越低越好。對已知 Public 的版本都算一次。
    python 98_v17_why.py [mv，預設 mvF10]"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import conf8  # noqa: E402
from conf8 import K8, official, se  # noqa: E402

W16 = np.array([1.0, 0.5, 2.0, 2.0, 1.0, 1.0, 3.0, 0.5])
W17 = np.array([0.75, 0.0, 0.75, 0.375, 1.0, 1.5625, 3.0, 0.9375])
CH = {"習慣 1→0.75": {0: 0.75}, "SEQ 0.5→0": {1: 0.0}, "res 2→0.75": {2: 0.75}, "ply 2→0.375": {3: 0.375}, "res＋ply 一起": {2: 0.75, 3: 0.375},
      "加權殘差 1→1.56": {5: 1.5625}, "HD 0.5→0.94": {7: 0.9375}}
TEMP = 0.06


def best_tau(S, gold):
    taus = np.exp(np.linspace(np.log(0.1), np.log(50.0), 400))
    ce = []
    for t in taus:
        X = S / t
        X = X - X.max(1, keepdims=True)
        ce.append(np.mean(np.log(np.exp(X).sum(1)) - X[np.arange(len(gold)), gold]))
    return float(taus[int(np.argmin(ce))])


def cap_sinkhorn(S, temp=TEMP, iters=100):
    L = (S - S.mean()) / (S.std() + 1e-12) / temp
    for _ in range(iters):
        L = L - np.logaddexp.reduce(L, axis=1, keepdims=True)
        L = L - np.maximum(np.logaddexp.reduce(L, axis=0, keepdims=True), 0)
    return L - np.logaddexp.reduce(L, axis=1, keepdims=True)


def structure_stats(S, ng):
    """沒有答案也能算的出題結構一致性。回傳 dict。"""
    multi = np.isin(ng, (2, 3, 5))
    top1 = S.argmax(1)
    out = {"撞名題數(2/3/5)": int(multi.sum() - len(set(top1[multi])))}
    for n in (2, 3, 5):
        out[f"撞名{n}盤"] = int((ng == n).sum() - len(set(top1[ng == n])))
    L = cap_sinkhorn(S[multi])
    P = np.exp(L)
    out["重排後最大機率"] = float(P.max(1).mean())
    out["重排改第一名"] = float(np.mean(L.argmax(1) != top1[multi]))
    m3 = np.clip(P[ng[multi] == 3].sum(0), 0, 1)
    out["1盤落在3盤玩家"] = float(np.mean(m3[top1[ng == 1]] > 0.5))
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mv = args[0] if args else "mvF10"
    D = conf8.load_v3(mv)
    Z, gold, dev, fold, ng = D["Z"], D["gold"], D["dev"], D["fold"], D["ng"]
    b = official(Z @ W16, gold)
    one = dev & (ng == 1)
    c = best_tau((Z @ W16)[one], gold[one]) / best_tau((Z @ W17)[one], gold[one])
    print(f"mv = {mv}；v16 權重 v3 開發折 {b[dev].mean():.4f}（應約 0.7994；" + " ".join(f"{n}盤 {b[dev & (ng == n)].mean():.4f}" for n in (1, 2, 3, 5))
          + f"）；v17 分數的尺度校正倍數 {c:.3f}（先前另算的是 1.263）")

    def v3_line(d):
        return (f"{d[dev].mean():+.4f} ± {se(d[dev]):.4f}（各折 " + " ".join(f"{d[fold == f].mean():+.4f}" for f in (0, 1, 2))
                + "；" + " ".join(f"{n}盤 {d[dev & (ng == n)].mean():+.4f}" for n in (1, 2, 3, 5)) + f"；變好 {int((d[dev] > 0).sum())}、變差 {int((d[dev] < 0).sum())}）")

    pools = {n: conf8.load_lno(n, mv) for n in ("pub2", "priv2", "v3")}
    PB = {n: official(L["Z"] @ W16, L["gold"]) for n, L in pools.items()}

    def lno_line(w):
        txt, alld = [], []
        for n, L in pools.items():
            d = official(L["Z"] @ w, L["gold"]) - PB[n]
            cl = L["clean"]
            txt.append(f"{n} {d[cl & (L['ng'] == 1)].mean():+.4f}／{d[cl & (L['ng'] == 2)].mean():+.4f}")
            alld.append(d[cl])
        alld = np.concatenate(alld)
        return "自測（1 盤／2 盤）" + "  ".join(txt) + f"｜三池合計 {alld.mean():+.4f} ± {se(alld):.4f}"

    def mod(w, ch):
        w = w.copy()
        for k, v in ch.items():
            w[k] = v
        return w

    print("\n== A／B. v17 對 v16（v3 是樣本內：v17 的權重就是在這三折上調的）==")
    print(f"  v17 全部：v3 {v3_line(official(Z @ W17, gold) - b)}\n            {lno_line(W17)}")
    print("  -- 從 v16 一次只改一項 --")
    for lab, ch in CH.items():
        w = mod(W16, ch)
        print(f"  {lab:<14} v3 {v3_line(official(Z @ w, gold) - b)}\n            {lno_line(w)}", flush=True)
    print("  -- 從 v17 一次還原一項（數字 = 還原後對 v16 的差；跟「v17 全部」比就知道那一項貢獻多少）--")
    for lab, ch in CH.items():
        w = mod(W17, {k: W16[k] for k in ch})
        print(f"  還原 {lab:<12} v3 {v3_line(official(Z @ w, gold) - b)}\n            {lno_line(w)}", flush=True)

    print("\n== B2. 各成分單獨的分數：v3 真題（開發折 1 盤／2 盤／3 盤／5 盤）對 三個自測池（乾淨 1 盤／2 盤）==")
    for i, k in enumerate(K8[:7]):
        a = official(Z[..., i], gold)
        txt = "  ".join(f"{n} {official(L['Z'][..., i], L['gold'])[L['clean'] & (L['ng'] == 1)].mean():.3f}／{official(L['Z'][..., i], L['gold'])[L['clean'] & (L['ng'] == 2)].mean():.3f}" for n, L in pools.items())
        print(f"  {k:<4} v3 真題 " + "／".join(f"{a[dev & (ng == n)].mean():.3f}" for n in (1, 2, 3, 5)) + f"｜自測 {txt}")
    for n, L in pools.items():
        print(f"  [{n} 自測] v16 權重：乾淨 1 盤 {PB[n][L['clean'] & (L['ng'] == 1)].mean():.4f}、2 盤 {PB[n][L['clean'] & (L['ng'] == 2)].mean():.4f}")

    print("\n== C. 正式題（沒有答案）的出題結構一致性；越小越好的：撞名題數、1 盤落在 3 盤玩家；越大越好的：重排後最大機率 ==")
    W4 = W16.copy()
    W4[6] = 4.0
    VERS = [("v10（D×4）Public 0.8743", "mvD", W4), ("v12（D7×3）0.8827", "mvD7", W16), ("v13（D78×3）0.8810", "mvD78", W16),
            ("D789×3（沒上傳）", "mvD789", W16), ("D10×3（沒上傳）", "mvD10", W16), ("v16（F10×3）0.8866", "mvF10", W16), ("v17（F10、新權重）0.8788", "mvF10", W17 * c)]
    for lab, ch in CH.items():
        VERS.append((f"v16＋{lab}", "mvF10", mod(W16, ch)))
    cache = {}
    for lab, m, w in VERS:
        txt = []
        for sp in ("public", "private"):
            if (sp, m) not in cache:
                cache[(sp, m)] = conf8.load_test2(sp, m)
            T = cache[(sp, m)]
            st = structure_stats(T["Z"] @ w, T["ng"])
            txt.append(f"{sp}：撞名 {st['撞名題數(2/3/5)']:>3}（2盤 {st['撞名2盤']}、3盤 {st['撞名3盤']}、5盤 {st['撞名5盤']}）、重排後最大機率 {st['重排後最大機率']:.3f}、"
                       f"重排改第一名 {st['重排改第一名']:.3f}、1盤落在3盤玩家 {st['1盤落在3盤玩家']:.3f}")
        print(f"  {lab}\n      " + "\n      ".join(txt), flush=True)
