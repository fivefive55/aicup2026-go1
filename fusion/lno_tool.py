"""lno_tool：把 v7 合併裡的 mv（可學習池化模型 D）換成新模型，在「留 n 盤自測」三個池上算分數。

用途與用法：
  主對話訓練出新的可學習池化模型後，只要給它的每盤向量檔，就能算出「把 v7 裡的 mv 換成新模型」
  在 pub2、priv2、v3 三個自測池上的分數（與對 v7 的差）。
  lno_tool.py --mv-test2 PATH --mv-v3 PATH [--name 名稱] [--weight 4.0] [--add]
    --mv-test2  正式新題的每盤向量 npz（欄位 owner、kind、emb；同 B\\nv15\\mvD_test2.npz 格式），用在 pub2、priv2
    --mv-v3     v3 池的（同 B\\nv15\\mvD_v3.npz 格式）；兩個參數可只給其中一個（只算對應的池）
    --weight    新 mv 成分在合併裡的權重（預設 4.0，同 v7）
    --add       不取代，而是在原本的 D（權重 4 不動）之外再加上新模型（權重用 --weight）
  題目清單照 30_lno_make.py 完全一樣的方式重建（種子 20261116），並 assert 跟 B\\fable\\lno\\<池>.npz 的 gold、ng 相同。

這個自測只用候選人自己的棋，不用題目答案。
注意：3、5 盤題的正解候選人只剩 7、5 盤，絕對分數偏低，主要看 1、2 盤題與版本間的差。
注意：如果模型用正式候選池的棋微調過（測試時微調），題目盤也被模型看過，這個自測會高估；
      要先把每位候選人的題目盤留在微調之外才有效。
「沒有分身」那組數字：另外只算正解候選人沒有分身的題目（依 B\\fable\\61_twins.npz，每位候選人與他人的最大似然比 < -20）。
  正式池約 15% 候選人有分身（同一人被當成兩位候選人），這些題目模型再好也不會動，比較模型時要另外看沒有分身的分數。
已驗證：pub2 池的混合分數跟實際 Public 新題分數很接近（v4 0.682 vs 0.683；v6A 0.712 vs 0.713）。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flib3 import B, KEYS, W7, load_lno, mixscore, nrm, official, zrow  # noqa: E402

SRC = {"pub2": (B + r"\tests_v2\x\tests\player_identification_candidates2_public.csv", "test2"),
       "priv2": (B + r"\tests_v2\x\tests\player_identification_candidates2_private.csv", "test2"),
       "v3": (B + r"\bench\v3_8001\player_identification_candidates_val.csv", "v3")}
TWINS = os.path.join(os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go"), r"fable\61_twins.npz")
PLAN = [1, 1, 1, 1, 2, 2, 3, 3, 5]
NGS = (1, 2, 3, 5)


def rebuild(name):
    """照 30_lno_make.py 重建題目清單。回傳 cand, cids, rows_of, gcand, Qc, QH, Qn。"""
    csv, _ = SRC[name]
    rng = np.random.default_rng(20261116)
    cand = pd.read_csv(csv, dtype=str, keep_default_na=False)
    cids = sorted(cand["player_id"].unique())
    ci = {c: i for i, c in enumerate(cids)}
    rows_of = {c: g.index.to_numpy() for c, g in cand.groupby("player_id", sort=False)}
    gcand = np.array([ci[c] for c in cand["player_id"]])
    Qc, QH = [], []
    for c in cids:
        r = rows_of[c]
        for n in PLAN:
            Qc.append(ci[c])
            QH.append(rng.choice(r, n, replace=False))
    Qc = np.array(Qc)
    Qn = np.array([len(h) for h in QH])
    return cand, cids, rows_of, gcand, Qc, QH, Qn


def make_funcs(cand, cids, rows_of, gcand, Qc, QH):
    C = len(cids)

    def align(z):
        own, kind = z["owner"], z["kind"]
        idx = np.zeros(len(cand), np.int64)
        for c in cids:
            r = np.where((own == c) & (kind == "cand"))[0]
            assert len(r) == len(rows_of[c])
            idx[rows_of[c]] = r
        return idx

    def sums(Y, ok):
        Yo = Y * ok[:, None]
        sc = np.zeros((C, Y.shape[1]))
        np.add.at(sc, gcand, Yo)
        nc = np.bincount(gcand, weights=ok.astype(float), minlength=C)
        sq = np.stack([Yo[h].sum(0) for h in QH])
        nq = np.array([ok[h].sum() for h in QH], float)
        return sc, nc, sq, nq

    def cos_lno(V):
        Q = len(Qc)
        sc, nc, sq, nq = sums(V, np.ones(len(V), bool))
        S = nrm(sq) @ nrm(sc).T
        S[np.arange(Q), Qc] = (nrm(sq) * nrm(sc[Qc] - sq)).sum(1)
        return S

    return align, sums, cos_lno


def fmt(s, ng):
    return f"混合 {mixscore(s, ng):.4f} | " + " ".join(f"{n}盤 {s[ng == n].mean():.4f}" for n in NGS)


def main():
    ap = argparse.ArgumentParser(description="v7 的 mv 換成新模型，在留 n 盤自測三池上評分")
    ap.add_argument("--mv-test2")
    ap.add_argument("--mv-v3")
    ap.add_argument("--name", default="new")
    ap.add_argument("--weight", type=float, default=4.0)
    ap.add_argument("--add", action="store_true")
    ap.add_argument("--wpow", type=float, default=0.0, help="多盤平均依手數^wpow 加權（0 = 等權，原本的做法）")
    ap.add_argument("--wjson", help="92_wsearch.py 輸出的權重 json")
    ap.add_argument("--wmode", default="byng", choices=["byng", "global"])
    ap.add_argument("--check", default=None, help="（驗證用）拿存檔的某成分（如 mv、mvB）跟新成分比對，印最大絕對差")
    a = ap.parse_args()
    if not a.mv_test2 and not a.mv_v3:
        ap.error("至少給 --mv-test2 或 --mv-v3 其中一個")
    path = {"pub2": a.mv_test2, "priv2": a.mv_test2, "v3": a.mv_v3}
    w7 = np.array([W7[k] for k in KEYS], np.float32)
    imv = KEYS.index("mv")
    deltas, d12 = {}, {}
    if os.path.exists(TWINS):
        twins = np.load(TWINS)
    else:
        twins = None
        print(f"（提示：找不到 {TWINS}，略過「沒有分身」的數字）")
    for name in ("pub2", "priv2", "v3"):
        if not path[name]:
            continue
        L = load_lno(name)
        gold, ng = L["gold"], L["ng"]
        cand, cids, rows_of, gcand, Qc, QH, Qn = rebuild(name)
        assert np.array_equal(Qc, gold) and np.array_equal(Qn, ng), f"{name}：重建的題目跟存檔不同"
        align, sums, cos_lno = make_funcs(cand, cids, rows_of, gcand, Qc, QH)
        z = np.load(path[name])
        V = nrm(z["emb"][align(z)].astype(np.float32))
        if a.wpow:  # 11/18 實驗 91：多盤平均依手數^wpow 加權（手數取自同順序的 kata2 檔）
            k2 = np.load(os.path.join(B, "nv15", f"kata2_{SRC[name][1]}.npz"))
            assert (k2["owner"] == z["owner"]).all() and (k2["kind"] == z["kind"]).all()
            V = V * (k2["cnt"].sum(1)[align(z)].astype(np.float32) ** a.wpow)[:, None]
        new = zrow(cos_lno(V)).astype(np.float32)
        Z = np.stack([L[k] for k in KEYS], -1).astype(np.float32)
        s_new = official(new, gold)
        s_old = official(L["mv"], gold)
        s_v7 = official(Z @ w7, gold)
        if a.add:
            comb = Z @ w7 + a.weight * new
            lab = f"v7 + {a.name}（權重 {a.weight:g}，另加）"
        else:
            Z2 = Z.copy()
            Z2[..., imv] = new
            w2 = w7.copy()
            w2[imv] = a.weight
            comb = Z2 @ w2
            lab = f"v7 的 mv 換成 {a.name}（權重 {a.weight:g}）"
        s_c = official(comb, gold)
        if a.wjson:  # 11/19 實驗 92：依盤數分組的權重（只用得到 7 個 v7 成分；mv 槽放新成分、權重取 F）；基準 = 上面的 comb
            import json
            WJ = json.load(open(a.wjson, encoding="utf-8"))[a.wmode]
            s_w = np.zeros_like(s_c)
            for n in NGS:
                wn = WJ[str(n)] if a.wmode == "byng" else WJ
                wv = np.array([wn["F"] if k == "mv" else wn[k] for k in KEYS], np.float32)
                Z3 = Z.copy()
                Z3[..., imv] = new
                r = ng == n
                s_w[r] = official((Z3 @ wv)[r], gold[r])
            dn = {n: s_w[ng == n].mean() - s_c[ng == n].mean() for n in NGS}
            print(f"  [權重 {a.wmode}] 對 {lab}：混合 {mixscore(s_w, ng) - mixscore(s_c, ng):+.4f}，" + "，".join(f"{n} 盤 {dn[n]:+.4f}" for n in NGS))
            if twins is not None:
                nm = (twins["S_" + name].max(axis=1) < -20)[gold]
                print(f"  [權重 {a.wmode}][沒有分身] 混合 {mixscore(s_w[nm], ng[nm]) - mixscore(s_c[nm], ng[nm]):+.4f}")
        print(f"== [{name}] 題目 {len(gold)}（{dict(zip(*np.unique(ng, return_counts=True)))}）==")
        if a.check:
            print(f"  [驗證] 新成分 vs 存檔 {a.check}：最大絕對差 {np.abs(new - L[a.check]).max():.2e}")
        print(f"  {a.name} 單獨      {fmt(s_new, ng)}")
        print(f"  存檔 D(mv) 單獨  {fmt(s_old, ng)}")
        print(f"  v7 合併（D）     {fmt(s_v7, ng)}")
        print(f"  {lab}  {fmt(s_c, ng)}")
        dm = mixscore(s_c, ng) - mixscore(s_v7, ng)
        d1 = s_c[ng == 1].mean() - s_v7[ng == 1].mean()
        d2 = s_c[ng == 2].mean() - s_v7[ng == 2].mean()
        print(f"  Δ 對 v7：混合 {dm:+.4f}，1 盤 {d1:+.4f}，2 盤 {d2:+.4f}")
        deltas[name] = dm
        d12[name] = (d1 + d2) / 2
        if twins is not None:
            S = twins["S_" + name]
            assert S.shape[0] == len(cids), f"{name}：分身矩陣大小 {S.shape[0]} 跟候選人數 {len(cids)} 不同"
            nomask = (S.max(axis=1) < -20)[gold]  # 正解候選人沒有分身的題目
            sn, ngn = s_c[nomask], ng[nomask]
            b_n, v_n = s_v7[nomask], s_c[nomask]
            print(f"  [沒有分身] 題目 {int(nomask.sum())}/{len(gold)}（{dict(zip(*np.unique(ngn, return_counts=True)))}）")
            print(f"  [沒有分身] v7 合併（D）     {fmt(b_n, ngn)}")
            print(f"  [沒有分身] {lab}  {fmt(v_n, ngn)}")
            dn = {n: v_n[ngn == n].mean() - b_n[ngn == n].mean() for n in NGS}
            print(f"  [沒有分身] Δ 對 v7：混合 {mixscore(v_n, ngn) - mixscore(b_n, ngn):+.4f}，"
                  + "，".join(f"{n} 盤 {dn[n]:+.4f}" for n in NGS))
    print("== 摘要 ==")
    print("  Δ(混合) " + "  ".join(f"{k} {v:+.4f}" for k, v in deltas.items()))
    if "pub2" in d12 and "priv2" in d12:
        print(f"  pub2、priv2 兩池 1+2 盤題平均的 Δ：{(d12['pub2'] + d12['priv2']) / 2:+.4f}")


if __name__ == "__main__":
    main()
