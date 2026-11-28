"""實驗 86：先前的實驗顯示習慣分支的價值幾乎全在「開局手順」（open、copen），逐手的局部特徵沒有貢獻。
所以再試三個開局手順型的特徵（都不分黑白、不分方向，樣本可以累積）：
  cbk1  角部手順的短前文：這個角裡「前一手（誰、位置）→ 我這手」（copen 用的是整段前文；這裡資料比較密）。前 80 手、每個角前 12 手，角內第 3 手起。
  cbk2  同上，前文是角內前兩手。角內第 4 手起。
  ford  佈局順序：我的前 12 手，每手的類型 = 落點那個角下之前（我的子數、對手子數，各封頂 2）＋線高（三線／四線／其他）；token = 前兩手的類型 → 這手的類型。
流程跟 82／83／83b 一樣：抽 token → 全體分布（訓練資料 24 萬盤）→ multinomial 計分 → 換進 v7 的習慣分支（v3 真題）＋留 n 盤自測三池。
    python 86_hab6b_opening.py"""
import glob
import os
import pickle
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hab6  # noqa: E402

H = hab6.H
FE = ("cbk1", "cbk2", "cbk3", "ford")
# 掃描用的環境變數（預設 = 第一次跑的設定）：HB_FIRST 整盤前幾手、HB_LOCAL 每個角前幾手、HB_ALPHA 平滑強度
FIRST, LOCAL = int(os.environ.get("HB_FIRST", "80")), int(os.environ.get("HB_LOCAL", "12"))
for f_ in FE:
    hab6.ALPHA[f_] = float(os.environ.get("HB_ALPHA", "1"))


def tokens2(sgf, me):
    me = "W" if str(me).upper().startswith("W") else "B"
    out = {n: [] for n in FE}
    seqs = {}
    k_my, types = 0, []
    for n, (c, m) in enumerate(H.MOVE.findall(sgf)):
        if n >= FIRST:
            break
        if len(m) != 2:
            continue
        x, y = H.COORD[m[0]], H.COORD[m[1]]
        mine = c == me
        if x == 9 or y == 9:
            if mine:
                k_my += 1
                if k_my <= 12:
                    t = "S"
                    out["ford"].append(",".join(types[-2:]) + ">" + t)
                    types.append(t)
            continue
        key = (x > 9, y > 9)
        lx, ly = (18 - x if x > 9 else x), (18 - y if y > 9 else y)
        seq = seqs.setdefault(key, [])
        if mine:
            k_my += 1
            if k_my <= 12:
                nm = sum(1 for w, _, _ in seq if w == "M")
                h = min(lx, ly)
                t = f"{min(nm, 2)}{min(len(seq) - nm, 2)}{'3' if h == 2 else ('4' if h == 3 else 'x')}"
                out["ford"].append(",".join(types[-2:]) + ">" + t)
                types.append(t)
            i = len(seq)
            if i < LOCAL:
                for name, ctx in (("cbk1", 1), ("cbk2", 2), ("cbk3", 3)):
                    if i >= ctx + 1:
                        reps = []
                        for sw in (False, True):
                            tr = [(w, b, a) if sw else (w, a, b) for w, a, b in seq[i - ctx:]] + [("M", ly, lx) if sw else ("M", lx, ly)]
                            reps.append(tr)
                        best = min(reps)
                        out[name].append("".join(f"{w}{a},{b};" for w, a, b in best))
        seq.append(("M" if mine else "O", lx, ly))
    return out


def job(a):
    f = tokens2(a[0], a[1])
    return {n: Counter(t) for n, t in f.items()}, {n: len(t) for n, t in f.items()}


def job_bg(chunk):
    res = [({n: Counter() for n in FE}, Counter()) for _ in range(2)]
    for s, me, ho in chunk:
        f = tokens2(s, me)
        for k in ((0, 1) if not ho else (0,)):
            for n, t in f.items():
                res[k][0][n].update(t)
                res[k][1][n] += len(t)
    return res


if __name__ == "__main__":
    from flib3 import B, KEYS, OUT, W7, dev_mask, load_lno, load_v7, official, zrow
    from lno_tool import rebuild
    D6 = os.path.join(OUT, "hab6")
    t0 = time.time()
    SRC = {"pub2": B + r"\tests_v2\x\tests\player_identification_candidates2_public.csv",
           "priv2": B + r"\tests_v2\x\tests\player_identification_candidates2_private.csv",
           "v3": B + r"\bench\v3_8001\player_identification_candidates_val.csv"}
    G = {}
    with Pool(12) as pool:
        for name, csv in SRC.items():
            cand = pd.read_csv(csv, dtype=str, keep_default_na=False)
            G[name] = {"cand": pool.map(job, list(zip(cand["sgf_content"], cand["color"])), chunksize=100), "owner": cand["player_id"].tolist()}
        test = pd.read_csv(os.path.join(B, "bench", "v3_8001", "player_identification_test_val.csv"), dtype=str, keep_default_na=False)
        qo, qs = [], []
        for _, r in test.iterrows():
            for i in range(1, int(r["num_games"]) + 1):
                if r[f"sgf_{i}"].strip():
                    qo.append(r["question_id"])
                    qs.append((r[f"sgf_{i}"], r[f"color_{i}"] or "B"))
        G["v3"]["query"], G["v3"]["qowner"] = pool.map(job, qs, chunksize=100), qo
        holdout = set(open(os.path.join(B, "bench", "v3_8001", "holdout_players.txt"), encoding="utf-8").read().split())
        items = []
        for f in sorted(glob.glob(os.path.join(B, "v11", "training", "train_*.csv"))):
            dd = pd.read_csv(f, usecols=["player_id", "color", "sgf_content"], dtype=str)
            for col in ("B", "W"):
                dc = dd[dd["color"] == col]
                dc = dc.sample(n=min(12000, len(dc)), random_state=0)
                items += [(s, col, p_ in holdout) for s, p_ in zip(dc["sgf_content"], dc["player_id"])]
        tot = [({n: Counter() for n in FE}, Counter()) for _ in range(2)]
        for res in pool.imap_unordered(job_bg, [items[i:i + 400] for i in range(0, len(items), 400)]):
            for k in range(2):
                for n in FE:
                    tot[k][0][n].update(res[k][0][n])
                tot[k][1].update(res[k][1])
    bg = {"official": tot[0], "v3": tot[1]}
    print("全體分布 token 種類：" + "、".join(f"{n} {len(tot[0][0][n]):,}（共 {tot[0][1][n]:,}）" for n in FE) + f"；{time.time() - t0:.0f} 秒", flush=True)

    # ---- v3 真題 ----
    p, C, base = load_v7()
    dev = dev_mask(p)
    R0 = np.load(os.path.join(D6, "real_v3.npz"))
    NF = H.NEW_FORMAT
    raw0 = sum(w * R0[n].astype(np.float64) for n, w in NF.items())
    rest = base - W7["hab"] * C["hab"]
    b7 = official(base, p.gold)
    ci = {c: i for i, c in enumerate(p.cids)}
    qi = {q: i for i, q in enumerate(p.qids)}
    gcand = np.array([ci[o] for o in G["v3"]["owner"]])
    qq = np.array([qi[o] for o in G["v3"]["qowner"]])
    R = {f: hab6.score_real(f, [g[0][f] for g in G["v3"]["cand"]], [g[1][f] for g in G["v3"]["cand"]], gcand, len(p.cids),
                            [g[0][f] for g in G["v3"]["query"]], qq, len(p.qids), bg["v3"]) for f in FE}
    # ---- 留 n 盤自測 ----
    tw = np.load(os.path.join(OUT, "61_twins.npz"))
    w7 = np.array([W7[k] for k in KEYS], np.float64)
    LN = {}
    for name in ("pub2", "priv2", "v3"):
        L = load_lno(name)
        cand, cids, rows_of, gc, Qc, QH, Qn = rebuild(name)
        assert G[name]["owner"] == cand["player_id"].tolist()
        S0 = np.load(os.path.join(D6, f"lno_{name}.npz"))
        S7 = np.stack([L[k] for k in KEYS], -1).astype(np.float64) @ w7
        tag = "v3" if name == "v3" else "official"
        LN[name] = dict(raw0=sum(w * S0[n].astype(np.float64) for n, w in NF.items()), gold=Qc, ng=Qn, rest=S7 - L["hab"], b=official(S7, Qc),
                        clean=tw[f"S_{name}"].max(1)[Qc] < -20,
                        S={f: hab6.score_lno(f, [g[0][f] for g in G[name]["cand"]], [g[1][f] for g in G[name]["cand"]], gc, len(cids), Qc, QH, bg[tag]) for f in FE})
        print(f"  [{name}] 自測分數完成 {time.time() - t0:.0f} 秒", flush=True)

    def run(label, spec):
        raw = raw0 + sum(w * R[f] for f, w in spec)
        d = official(rest + zrow(raw), p.gold) - b7
        line = (f"{label:<26} 習慣 {official(raw, p.gold)[dev].mean():.4f}｜v7 {d[dev].mean():+.4f}（" + " ".join(f"{d[p.fold == f].mean():+.3f}" for f in (0, 1, 2))
                + "；" + " ".join(f"{n}盤 {d[dev & (p.ng == n)].mean():+.3f}" for n in (1, 2, 3, 5)) + "）｜自測乾淨 1＋2 盤")
        mix = []
        for name, L in LN.items():
            dd = official(L["rest"] + zrow(L["raw0"] + sum(w * L["S"][f] for f, w in spec)), L["gold"]) - L["b"]
            line += f" {np.mean([dd[L['clean'] & (L['ng'] == n)].mean() for n in (1, 2)]):+.4f}"
            mix.append(np.mean([dd[L["ng"] == n].mean() for n in (1, 2, 3, 5)]))
        print(line + "｜混合 " + " ".join(f"{m:+.4f}" for m in mix), flush=True)

    print(f"\n基準 v7 {b7[dev].mean():.4f}；習慣單獨 {official(C['hab'], p.gold)[dev].mean():.4f}")
    for f in FE:
        print(f"  {f} 單獨：{official(R[f], p.gold)[dev].mean():.4f}")
        for w in (0.15, 0.25, 0.35, 0.5, 1.0):
            run(f"  ＋{f}×{w}", [(f, w)])
    for w in (0.15, 0.25, 0.35):
        run(f"  ＋cbk1、cbk2 各×{w}", [("cbk1", w), ("cbk2", w)])
        run(f"  ＋cbk2、cbk3 各×{w}", [("cbk2", w), ("cbk3", w)])
        run(f"  ＋cbk1、2、3 各×{w}", [("cbk1", w), ("cbk2", w), ("cbk3", w)])
    print(f"設定：FIRST={FIRST} LOCAL={LOCAL} ALPHA={hab6.ALPHA['cbk2']}")
    print(f"總時間 {time.time() - t0:.0f} 秒")
