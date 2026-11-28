"""實驗 87：(A) 留 n 盤自測對「稀疏的習慣特徵」有偏差，做一個公平版來確認；(B) cbk2＋cbk3 在 v3 真題的誠實估計。

(A) 偏差的來源：自測裡正解候選人只剩 10−n 盤，其他人有 10 盤。習慣分數對「這位候選人沒下過的 token」的懲罰是
    log(alpha·p / (N_c + alpha)) − log p = −log(1 + N_c/alpha)，N_c（候選人的 token 總數）越小懲罰越輕。
    正解候選人的 N_c 永遠比別人小一成（1 盤題）到一半（5 盤題）→ 每個沒看過的 token 都偏袒正解；token 越稀疏、越多、權重越大，偏得越多。
    公平版：一題留出正解候選人第 J 個位置的盤時，**每位候選人都拿掉自己第 J 個位置的盤**（大家都剩 10−n 盤）。只做 1、2 盤題。
    比較：現有習慣（NEW_FORMAT）在原版／公平版自測的分數；加 cbk2＋cbk3 之後的差在兩種自測各是多少。
(B) v3 真題：cbk2＋cbk3 加進習慣分支，權重在 (0, 0.15, 0.25, 0.35, 0.5) 裡兩折挑、第三折測；另外看疊在 HD 成分之後的差與逐題配對的標準誤。
    python 87_fair_lno.py     （cbk 的設定用 86 的預設：前 80 手、每角前 12 手、alpha 1）"""
import importlib.util
import os
import pickle
import re
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hab6  # noqa: E402

spec = importlib.util.spec_from_file_location("hab6b", os.path.join(HERE, "86_hab6b_opening.py"))
hab6b = importlib.util.module_from_spec(spec)
sys.modules["hab6b"] = hab6b            # 讓多行程的子行程找得到（檔名以數字開頭，不能直接 import）
spec.loader.exec_module(hab6b)
H = hab6.H
NF = H.NEW_FORMAT
CB = ("cbk2", "cbk3")
WG = (0, 0.15, 0.25, 0.35, 0.5)


def fair_scores(feat, cg, ctn, gcand, pos, C, Qc, QH, sel, bg, alpha):
    """公平版自測分數（只算 sel 這些題）：每題把所有候選人在「正解留出盤的位置」上的盤都拿掉。回傳 len(sel)×C。"""
    from scipy import sparse
    g_cnt, g_tot = bg
    vocab = {}
    for ct in cg:
        for t in ct:
            if t not in vocab:
                vocab[t] = len(vocab)
    V = len(vocab)
    Gm = hab6._matrix(cg, vocab).tocsr()
    A = sparse.csr_matrix((np.ones(len(cg), np.float32), (gcand, np.arange(len(cg)))), shape=(C, len(cg)))
    cc = (A @ Gm).tocsr()
    tn = np.asarray(ctn, float)
    N = np.bincount(gcand, weights=tn, minlength=C)
    pg = np.array([(g_cnt[feat].get(t, 0) + 0.5) / g_tot[feat] for t in vocab], np.float64)
    row_of = np.zeros((C, 10), np.int64)                   # 每位候選人第 j 個位置的盤 → 列號
    row_of[gcand, pos] = np.arange(len(cg))
    groups = {}
    for a, q in enumerate(sel):
        groups.setdefault(tuple(sorted(pos[QH[q]])), []).append(a)
    S = np.zeros((len(sel), C))
    for J, members in groups.items():
        rows = np.concatenate([QH[sel[a]] for a in members])
        T = np.unique(Gm[rows].indices)
        drop = sum(Gm[row_of[:, j]][:, T] for j in J)
        n = np.asarray((cc[:, T] - drop).todense(), np.float64)
        M = np.log(n + alpha * pg[T][None, :]) - np.log(pg[T])[None, :]
        lden = np.log(N - sum(tn[row_of[:, j]] for j in J) + alpha)
        for a in members:
            x = np.asarray(Gm[QH[sel[a]]][:, T].sum(0)).ravel()
            S[a] = M @ x - x.sum() * lden
    return S


if __name__ == "__main__":
    from flib3 import B, KEYS, OUT, W7, dev_mask, load_lno, load_v7, official, zrow
    from lno_tool import rebuild
    D6 = os.path.join(OUT, "hab6")
    t0 = time.time()
    bgn_path = os.path.join(D6, "bg_cbk.pkl")
    SRC = {"pub2": B + r"\tests_v2\x\tests\player_identification_candidates2_public.csv",
           "priv2": B + r"\tests_v2\x\tests\player_identification_candidates2_private.csv",
           "v3": B + r"\bench\v3_8001\player_identification_candidates_val.csv"}
    with Pool(12) as pool:
        CG = {}
        for name, csv in SRC.items():
            cand = pd.read_csv(csv, dtype=str, keep_default_na=False)
            CG[name] = pool.map(hab6b.job, list(zip(cand["sgf_content"], cand["color"])), chunksize=100)
        test = pd.read_csv(os.path.join(B, "bench", "v3_8001", "player_identification_test_val.csv"), dtype=str, keep_default_na=False)
        qo, qs = [], []
        for _, r in test.iterrows():
            for i in range(1, int(r["num_games"]) + 1):
                if r[f"sgf_{i}"].strip():
                    qo.append(r["question_id"])
                    qs.append((r[f"sgf_{i}"], r[f"color_{i}"] or "B"))
        QG = pool.map(hab6b.job, qs, chunksize=100)
        if os.path.exists(bgn_path):
            bgc = pickle.load(open(bgn_path, "rb"))
        else:
            import glob
            holdout = set(open(os.path.join(B, "bench", "v3_8001", "holdout_players.txt"), encoding="utf-8").read().split())
            items = []
            for f in sorted(glob.glob(os.path.join(B, "v11", "training", "train_*.csv"))):
                dd = pd.read_csv(f, usecols=["player_id", "color", "sgf_content"], dtype=str)
                for col in ("B", "W"):
                    dc = dd[dd["color"] == col]
                    dc = dc.sample(n=min(12000, len(dc)), random_state=0)
                    items += [(s, col, p_ in holdout) for s, p_ in zip(dc["sgf_content"], dc["player_id"])]
            tot = [({n: Counter() for n in hab6b.FE}, Counter()) for _ in range(2)]
            for res in pool.imap_unordered(hab6b.job_bg, [items[i:i + 400] for i in range(0, len(items), 400)]):
                for k in range(2):
                    for n in hab6b.FE:
                        tot[k][0][n].update(res[k][0][n])
                    tot[k][1].update(res[k][1])
            bgc = {"official": tot[0], "v3": tot[1]}
            pickle.dump(bgc, open(bgn_path, "wb"))
    print(f"token 與全體分布完成 {time.time() - t0:.0f} 秒", flush=True)
    bgo = {t: pickle.load(open(os.path.join(OUT, f"habit_bg_{t}.pkl"), "rb")) for t in ("official", "v3")}

    # ---------- (B) v3 真題 ----------
    p, C, base = load_v7()
    dev = dev_mask(p)
    R0 = np.load(os.path.join(D6, "real_v3.npz"))
    raw0 = sum(w * R0[n].astype(np.float64) for n, w in NF.items())
    rest = base - W7["hab"] * C["hab"]
    cand3 = pd.read_csv(SRC["v3"], dtype=str, keep_default_na=False)
    ci = {c: i for i, c in enumerate(p.cids)}
    qi = {q: i for i, q in enumerate(p.qids)}
    gcand3 = np.array([ci[o] for o in cand3["player_id"]])
    qq = np.array([qi[o] for o in qo])
    Rc = sum(hab6.score_real(f, [g[0][f] for g in CG["v3"]], [g[1][f] for g in CG["v3"]], gcand3, len(p.cids),
                             [g[0][f] for g in QG], qq, len(p.qids), bgc["v3"]) for f in CB)
    HDre = re.compile(r"HD\[(\d+)\]")
    hd_of = lambda s: 1.0 if ((m := HDre.search(s)) and m.group(1) != "0") else 0.0  # noqa: E731
    cand3["hd"] = cand3["sgf_content"].map(hd_of)
    g = cand3.groupby("player_id")["hd"].agg(["sum", "count"]).loc[p.cids]
    pp = (g["sum"].to_numpy() + cand3["hd"].mean() * 2) / (g["count"].to_numpy() + 2)
    tt = test.set_index("question_id")
    qh = [[hd_of(tt.loc[q, f"sgf_{i}"]) for i in range(1, int(tt.loc[q, "num_games"]) + 1)] for q in p.qids]
    k, n = np.array([sum(h) for h in qh])[:, None], np.array([len(h) for h in qh])[:, None]
    HD3 = 0.5 * zrow(k * np.log(pp)[None, :] + (n - k) * np.log(1 - pp)[None, :])
    print("\n== (B) v3 真題：習慣分支加 w·(cbk2＋cbk3) ==")
    for tag, extra in (("v7", 0.0), ("v7＋HD", HD3)):
        sc = {w: official(rest + zrow(raw0 + w * Rc) + extra, p.gold) for w in WG}
        out = np.zeros(len(p.gold))
        picks = []
        for t in (0, 1, 2):
            tr = np.isin(p.fold, [f for f in (0, 1, 2) if f != t])
            best = max(WG, key=lambda w: sc[w][tr].mean())
            picks.append(best)
            out[p.fold == t] = sc[best][p.fold == t]
        d = (out - sc[0])[dev]
        print(f"  [{tag}] 基準 {sc[0][dev].mean():.4f}；兩折挑權重、第三折測：{d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}（各折挑的 w {picks}；各折 "
              + " ".join(f"{(out - sc[0])[p.fold == f].mean():+.4f}" for f in (0, 1, 2)) + "）")
        for w in WG[1:]:
            d = (sc[w] - sc[0])[dev]
            print(f"     固定 w={w}：{d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}（各折 " + " ".join(f"{(sc[w] - sc[0])[p.fold == f].mean():+.4f}" for f in (0, 1, 2))
                  + "；" + " ".join(f"{m}盤 {(sc[w] - sc[0])[dev & (p.ng == m)].mean():+.4f}" for m in (1, 2, 3, 5)) + f"；變好 {int((d > 0).sum())} 題、變差 {int((d < 0).sum())} 題）")

    # ---------- (A) 原版 vs 公平版自測（1、2 盤題）----------
    tw = np.load(os.path.join(OUT, "61_twins.npz"))
    w7 = np.array([W7[k_] for k_ in KEYS], np.float64)
    print("\n== (A) 留 n 盤自測的 1、2 盤題：原版 vs 公平版（每位候選人都拿掉同位置的盤）==")
    for name in ("pub2", "priv2", "v3"):
        L = load_lno(name)
        cand, cids, rows_of, gc, Qc, QH, Qn = rebuild(name)
        pos = np.zeros(len(cand), np.int64)
        for c in cids:
            pos[rows_of[c]] = np.arange(len(rows_of[c]))
        d = pickle.load(open(os.path.join(D6, f"games_{name}.pkl"), "rb"))
        tag = "v3" if name == "v3" else "official"
        sel = np.where(Qn <= 2)[0]
        gold, ng = Qc[sel], Qn[sel]
        clean = tw[f"S_{name}"].max(1)[gold] < -20
        S0 = np.load(os.path.join(D6, f"lno_{name}.npz"))
        rest_l = (np.stack([L[k_] for k_ in KEYS], -1).astype(np.float64) @ w7 - L["hab"])[sel]
        old_raw = sum(w * S0[f].astype(np.float64) for f, w in NF.items())[sel]
        old_cb = sum(hab6.score_lno(f, [g_[0][f] for g_ in CG[name]], [g_[1][f] for g_ in CG[name]], gc, len(cids), Qc, QH, bgc[tag]) for f in CB)[sel]
        fair_raw = sum(w * fair_scores(f, [g_[0][f] for g_ in d["cand"]], [g_[1][f] for g_ in d["cand"]], gc, pos, len(cids), Qc, QH, sel, bgo[tag], hab6.ALPHA[f])
                       for f, w in NF.items())
        fair_cb = sum(fair_scores(f, [g_[0][f] for g_ in CG[name]], [g_[1][f] for g_ in CG[name]], gc, pos, len(cids), Qc, QH, sel, bgc[tag], hab6.ALPHA[f]) for f in CB)

        def rep(lab, raw, cb):
            ha = official(raw, gold)
            b = official(rest_l + zrow(raw), gold)
            line = f"  [{name}] {lab}：習慣單獨 1 盤 {ha[ng == 1].mean():.4f}、2 盤 {ha[ng == 2].mean():.4f}；v7 乾淨題 1 盤 {b[clean & (ng == 1)].mean():.4f}、2 盤 {b[clean & (ng == 2)].mean():.4f}｜加 w·(cbk2＋cbk3) 的差（乾淨 1 盤／2 盤）"
            for w in WG[1:]:
                dd = official(rest_l + zrow(raw + w * cb), gold) - b
                line += f"  w={w}: {dd[clean & (ng == 1)].mean():+.4f}／{dd[clean & (ng == 2)].mean():+.4f}"
            print(line, flush=True)

        rep("原版", old_raw, old_cb)
        rep("公平版", fair_raw, fair_cb)
        print(f"     （{time.time() - t0:.0f} 秒）", flush=True)
