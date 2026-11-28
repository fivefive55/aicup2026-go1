"""實驗 88：定稿候選「v9hd ＋ cbk2＋cbk3」（11/17；採用門檻：增益 ≥ +0.002 且 v3、公平版自測都為正）。

做法（設定都不重挑；cbk 用 86 的預設：前 80 手、每角前 12 手、alpha 1；權重 0.15）：
  習慣分支的原始分數 ＋ 0.15×(cbk2＋cbk3) → zrow → 取代 v7 裡的習慣成分（其他六個成分與權重不變）= v7cbk
  → 67_add_hd.py（＋0.5×zrow(HD)）→ rerank_structure_v2.py（ρ=0.3、τ1=0.38、1 盤題不設上限）→ tools\\make_submission_v2.py（原題沿用 fused_auto.csv）
同一條流程在 v3 真題（只算開發折 0–2）上跑一次，對照沒有 cbk 的 v9hd 流程。

    python 88_v9hd_cbk.py           全部（test2 → csv → v3 → 跟 submission_v9hd.csv 比對）
輸出：%AICUP_DATA%\\fable\\v9hd_cbk_test2\\（v7cbk、v7cbk_hd、struct、v3\\…、cbk_2_*.npz）
      %AICUP_OUT%\\submission_v9hd_cbk.csv（不上傳）"""
import glob
import importlib.util
import os
import pickle
import re
import subprocess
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
W_CBK = 0.15
W_HD = 0.5
SUB_OLD = os.path.join(os.environ.get("AICUP_OUT", r"C:\Users\User\Downloads\AICUP_圍棋玩家辨識"), "submission_v9hd.csv")
SUB_NEW = os.path.join(os.environ.get("AICUP_OUT", r"C:\Users\User\Downloads\AICUP_圍棋玩家辨識"), "submission_v9hd_cbk.csv")
HDre = re.compile(r"HD\[(\d+)\]")


def hd_of(s):
    m = HDre.search(s)
    return 1.0 if (m and m.group(1) != "0") else 0.0


def job_old(a):
    """現有六種習慣的每盤計數（跟 hab6.game_counters 的舊特徵部分相同）。"""
    f = H.feats(a[0], list(hab6.OLD), a[1])
    return ({n: Counter(set(t) if n in hab6.SETF else t) for n, t in f.items()},
            {n: (1 if n in hab6.SETF else len(t)) for n, t in f.items()})


def read_games(cand_csv, test_csv):
    cand = pd.read_csv(cand_csv, dtype=str, keep_default_na=False)
    test = pd.read_csv(test_csv, dtype=str, keep_default_na=False)
    qo, qs = [], []
    for _, r in test.iterrows():
        for i in range(1, int(r["num_games"]) + 1):
            if r[f"sgf_{i}"].strip():
                qo.append(r["question_id"])
                qs.append((r[f"sgf_{i}"], r[f"color_{i}"] or "B"))
    return cand, test, qo, qs


def pool_scores(pool, cand, qo, qs, qids, cids, groups):
    """groups：[(特徵名稱們, 每盤抽 token 的函式, 全體分布)]。回傳 {特徵: 題目×候選人的原始分數}。"""
    ci = {c: i for i, c in enumerate(cids)}
    qi = {q: i for i, q in enumerate(qids)}
    assert set(cand["player_id"]) == set(cids) and set(qo) == set(qids)
    gcand = np.array([ci[o] for o in cand["player_id"]])
    qq = np.array([qi[o] for o in qo])
    citems = list(zip(cand["sgf_content"], cand["color"]))
    out = {}
    for names, fn, bg in groups:
        cg = pool.map(fn, citems, chunksize=100)
        qg = pool.map(fn, qs, chunksize=100)
        for f in names:
            out[f] = hab6.score_real(f, [g[0][f] for g in cg], [g[1][f] for g in cg], gcand, len(cids),
                                     [g[0][f] for g in qg], qq, len(qids), bg)
    return out


def run(script, *args):
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", "-W", "ignore", script, *args], capture_output=True, text=True, encoding="utf-8")
    print("    " + (r.stdout.strip().replace("\n", "\n    ") or "(沒有輸出)"), flush=True)
    if r.returncode != 0:
        sys.exit(f"[錯誤] {os.path.basename(script)} 失敗：\n{r.stderr}")


def save(d, name, S, qids, cids):
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, f"scores_{name}.npz"), scores=S, question_ids=np.array(qids), candidate_ids=np.array(cids))


if __name__ == "__main__":
    from flib3 import B, OUT, W7, dev_mask, load_v7, official, zrow
    assert (hab6b.FIRST, hab6b.LOCAL, hab6.ALPHA["cbk2"], hab6.ALPHA["cbk3"]) == (80, 12, 1.0, 1.0), "cbk 要用 86 的預設設定（不要設 HB_* 環境變數）"
    t0 = time.time()
    D6 = os.path.join(OUT, "hab6")
    ODIR = os.path.join(OUT, "v9hd_cbk_test2")
    T2 = os.path.join(B, "tests_v2", "x", "tests")
    V3 = os.path.join(B, "bench", "v3_8001")
    TOOLS = os.path.join(os.path.dirname(HERE), "tools")
    os.makedirs(ODIR, exist_ok=True)
    bgo = {t: pickle.load(open(os.path.join(OUT, f"habit_bg_{t}.pkl"), "rb")) for t in ("official", "v3")}

    with Pool(12) as pool:
        # ---------- cbk 的全體分布（87 已經算好；不在就照 87 的做法重算）----------
        bgn_path = os.path.join(D6, "bg_cbk.pkl")
        if os.path.exists(bgn_path):
            bgc = pickle.load(open(bgn_path, "rb"))
        else:
            holdout = set(open(os.path.join(V3, "holdout_players.txt"), encoding="utf-8").read().split())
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

        # ---------- 1、2：正式題（test2）的 cbk 分數 → v7cbk ----------
        print("== 正式題（test2）：v7cbk = v7 − 習慣 ＋ zrow(習慣原始分數 ＋ 0.15×(cbk2＋cbk3)) ==", flush=True)
        for sp in ("public", "private"):
            z7 = np.load(os.path.join(B, "v2run", "v7score_test2", f"scores_2_{sp}.npz"), allow_pickle=False)
            qids, cids = [str(x) for x in z7["question_ids"]], [str(x) for x in z7["candidate_ids"]]
            hab_z = np.load(os.path.join(B, "v2run", "v5dscore_test2", f"parts_2_{sp}.npz"))["hab"].astype(np.float64)
            raw = None                                   # 上傳流程用的習慣原始分數（tools\habits.py 的輸出）：找 zrow 後跟 v7 的習慣成分一樣的那份
            for hd_ in ("habitnew2_test2", "habitnew_test2", "habit_new"):
                h = np.load(os.path.join(B, "v2run", hd_, f"scores_2_{sp}.npz"), allow_pickle=False)
                if [str(x) for x in h["question_ids"]] == qids and [str(x) for x in h["candidate_ids"]] == cids \
                        and np.abs(zrow(h["scores"].astype(np.float64)) - hab_z).max() < 1e-4:
                    raw, raw_dir = h["scores"].astype(np.float64), hd_
                    break
            assert raw is not None, "找不到跟 v7 習慣成分對得上的習慣原始分數"
            cand, test, qo, qs = read_games(os.path.join(T2, f"player_identification_candidates2_{sp}.csv"), os.path.join(T2, f"player_identification_test2_{sp}.csv"))
            S = pool_scores(pool, cand, qo, qs, qids, cids, [(CB, hab6b.job, bgc["official"]), (tuple(NF), job_old, bgo["official"])])
            mine = sum(w * S[f] for f, w in NF.items())
            Rc = S["cbk2"] + S["cbk3"]
            new_hab = zrow(raw + W_CBK * Rc)
            S7 = z7["scores"].astype(np.float64)
            new = S7 - W7["hab"] * hab_z + W7["hab"] * new_hab
            save(os.path.join(ODIR, "v7cbk"), f"2_{sp}", new, qids, cids)
            np.savez_compressed(os.path.join(ODIR, f"cbk_2_{sp}.npz"), cbk2=S["cbk2"], cbk3=S["cbk3"], hab_raw=raw, question_ids=np.array(qids), candidate_ids=np.array(cids))
            print(f"  [{sp}] {len(qids)} 題 × {len(cids)} 位候選人、題目盤 {len(qs):,}、候選盤 {len(cand):,}；習慣原始分數來自 v2run\\{raw_dir}"
                  f"（zrow 後跟 v7 的習慣成分最大差 {np.abs(zrow(raw) - hab_z).max():.1e}；我用 hab6 重算的原始分數跟它最大差 {np.abs(mine - raw).max():.1e}）；"
                  f"習慣成分第一名改變 {np.mean(new_hab.argmax(1) != hab_z.argmax(1)):.3f}、v7 第一名改變 {np.mean(new.argmax(1) != S7.argmax(1)):.3f}；{time.time() - t0:.0f} 秒", flush=True)

        # ---------- 5 的準備：v3 的 cbk 分數 ----------
        p, C, base = load_v7()
        cand3, test3, qo3, qs3 = read_games(os.path.join(V3, "player_identification_candidates_val.csv"), os.path.join(V3, "player_identification_test_val.csv"))
        S3 = pool_scores(pool, cand3, qo3, qs3, p.qids, p.cids, [(CB, hab6b.job, bgc["v3"])])

    # ---------- 3、4：加 HD → 結構重排第二版 → 上傳檔 ----------
    print("\n== 正式題：67_add_hd → rerank_structure_v2 → make_submission_v2 ==", flush=True)
    run(os.path.join(HERE, "67_add_hd.py"), "--scores", os.path.join(ODIR, "v7cbk"), "--hd", os.path.join(OUT, "hd_term_test2"), "--out", os.path.join(ODIR, "v7cbk_hd"), "--w", str(W_HD))
    run(os.path.join(HERE, "rerank_structure_v2.py"), "--scores", os.path.join(ODIR, "v7cbk_hd"), "--tests", T2, "--out", os.path.join(ODIR, "struct"), "--rho", "0.3", "--tau1", "0.38")
    run(os.path.join(TOOLS, "make_submission_v2.py"), "--old", os.path.join(B, "submit_check", "fused_auto.csv"), "--new-scores", os.path.join(ODIR, "struct"),
        "--tests", T2, "--method", "none", "--out", SUB_NEW)

    # ---------- 跟 submission_v9hd.csv 比對 ----------
    print("\n== 跟 submission_v9hd.csv 比對 ==", flush=True)
    a, b = pd.read_csv(SUB_OLD, dtype=str), pd.read_csv(SUB_NEW, dtype=str)
    cols = [f"top_{i}" for i in range(1, 6)]
    assert list(a.columns) == list(b.columns) and a["question_id"].tolist() == b["question_id"].tolist()
    print(f"  列數：v9hd {len(a)}、v9hd_cbk {len(b)}；題號順序相同")
    ref = pd.read_csv(os.path.join(B, "submit_check", "fused_auto.csv"), dtype=str)
    print(f"  原題 800 列：跟 v9hd 不同 {int((a[cols].iloc[:800] != b[cols].iloc[:800]).any(axis=1).sum())} 列；跟 fused_auto.csv 不同 {int((ref[cols].to_numpy() != b[cols].iloc[:800].to_numpy()).any(axis=1).sum())} 列")
    ai, bi = a.set_index("question_id"), b.set_index("question_id")
    for sp in ("public", "private"):
        t = pd.read_csv(os.path.join(T2, f"player_identification_test2_{sp}.csv"), dtype=str, usecols=["question_id", "num_games"])
        q = t["question_id"].tolist()
        A, Bm = ai.loc[q, cols].to_numpy(), bi.loc[q, cols].to_numpy()
        anyd = (A != Bm).any(1)
        top1 = A[:, 0] != Bm[:, 0]
        setd = np.array([set(x) != set(y) for x, y in zip(A, Bm)])
        ng = t["num_games"].astype(int).to_numpy()
        print(f"  新題 {sp}（{len(q)} 題）：有任何不同 {int(anyd.sum())} 列（第一名不同 {int(top1.sum())}、前五名的人不同 {int(setd.sum())}、只有順序不同 {int((anyd & ~setd).sum())}）；"
              "依盤數（任何不同／第一名不同）：" + "、".join(f"{n} 盤 {int(anyd[ng == n].sum())}／{int(top1[ng == n].sum())}" for n in (1, 2, 3, 5)))
        zs = np.load(os.path.join(OUT, "v9hd_struct_test2", f"scores_2_{sp}.npz"), allow_pickle=False)   # 核對：上傳的 v9hd 就是這份分數檔的前五名
        cz = np.array([str(x) for x in zs["candidate_ids"]])
        same = (cz[np.argsort(-zs["scores"].astype(float), axis=1)[:, :5]] == ai.loc[[str(x) for x in zs["question_ids"]], cols].to_numpy()).all()
        print(f"     （核對：fable\\v9hd_struct_test2 的前五名跟 submission_v9hd.csv 的 {sp} 新題完全相同：{bool(same)}）")

    # ---------- 5：同一條流程在 v3 真題（開發折）----------
    print("\n== v3 真題（開發折 0–2）：同一條流程，有沒有 cbk ==", flush=True)
    dev = dev_mask(p)
    R0 = np.load(os.path.join(D6, "real_v3.npz"))
    raw0 = sum(w * R0[n].astype(np.float64) for n, w in NF.items())
    print(f"  核對：習慣原始分數 zrow 後跟 v7 的習慣成分最大差 {np.abs(zrow(raw0) - C['hab']).max():.1e}")
    Rc3 = S3["cbk2"] + S3["cbk3"]
    cb3 = base - W7["hab"] * C["hab"] + W7["hab"] * zrow(raw0 + W_CBK * Rc3)
    cand3["hd"] = cand3["sgf_content"].map(hd_of)
    g = cand3.groupby("player_id")["hd"].agg(["sum", "count"]).loc[p.cids]
    pp = (g["sum"].to_numpy() + cand3["hd"].mean() * 2) / (g["count"].to_numpy() + 2)
    tt = test3.set_index("question_id")
    qh = [[hd_of(tt.loc[q, f"sgf_{i}"]) for i in range(1, int(tt.loc[q, "num_games"]) + 1)] for q in p.qids]
    k, n = np.array([sum(h) for h in qh])[:, None], np.array([len(h) for h in qh])[:, None]
    HD3 = k * np.log(pp)[None, :] + (n - k) * np.log(1 - pp)[None, :]
    D3 = os.path.join(ODIR, "v3")
    save(os.path.join(D3, "hd"), "val", HD3, p.qids, p.cids)
    res = {}
    for tag, M in (("v7", base), ("v7cbk", cb3)):
        save(os.path.join(D3, tag), "val", M, p.qids, p.cids)
        run(os.path.join(HERE, "67_add_hd.py"), "--scores", os.path.join(D3, tag), "--hd", os.path.join(D3, "hd"), "--out", os.path.join(D3, tag + "_hd"), "--w", str(W_HD), "--splits", "val")
        run(os.path.join(HERE, "rerank_structure_v2.py"), "--scores", os.path.join(D3, tag + "_hd"), "--tests", V3, "--out", os.path.join(D3, tag + "_struct"), "--splits", "val", "--rho", "0.3", "--tau1", "0.38")
        res[tag] = [official(M, p.gold)] + [official(np.load(os.path.join(D3, tag + s, "scores_val.npz"))["scores"].astype(float), p.gold) for s in ("_hd", "_struct")]
    for i, lab in enumerate(("合併（不加 HD、不重排）", "＋0.5×HD", "＋0.5×HD＋結構重排第二版（= v9hd 的流程）")):
        s0, s1 = res["v7"][i], res["v7cbk"][i]
        d = (s1 - s0)[dev]
        print(f"  {lab}：沒有 cbk {s0[dev].mean():.4f} → 有 cbk {s1[dev].mean():.4f}，差 {d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}"
              f"（各折 " + " ".join(f"{(s1 - s0)[p.fold == f].mean():+.4f}" for f in (0, 1, 2)) + "；"
              + " ".join(f"{m}盤 {(s1 - s0)[dev & (p.ng == m)].mean():+.4f}" for m in (1, 2, 3, 5)) + f"；變好 {int((d > 0).sum())} 題、變差 {int((d < 0).sum())} 題）", flush=True)
    gd = p.gold[dev]
    ngd = p.ng[dev]
    m235 = np.isin(ngd, (2, 3, 5))
    print(f"  （v3 開發折的出題結構：2／3／5 盤題 {int(m235.sum())} 題的正解有 {len(set(gd[m235]))} 位不同的人；"
          f"1 盤題 {int((ngd == 1).sum())} 題的正解裡，同時是 3 盤題正解的有 {int(np.isin(gd[ngd == 1], gd[ngd == 3]).sum())} 題）")
    print(f"\n完成，{time.time() - t0:.0f} 秒。上傳檔候選：{SUB_NEW}（沒有上傳）")
