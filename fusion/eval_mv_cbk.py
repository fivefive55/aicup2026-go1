"""11/17：新的可學習池化模型（D7、D7x、D8…）以 v9hd_cbk（目前最好，Public 0.8743）為基準評估，並可直接產生候選上傳檔。

基準 = 88_v9hd_cbk.py 的 v7cbk（v7 的習慣成分換成「原始分數 ＋ 0.15×(cbk2＋cbk3)」）→ ＋0.5×HD → 結構重排第二版。
這支只改 mv 成分：v7cbk − 4·zrow(cos D) ＋ wD·zrow(cos D) ＋ wN·zrow(cos 新)，其他照舊。

    python eval_mv_cbk.py mvD7                  v3 開發折：各種 (wD, wN) 組合加 HD 後的分數，對照 v9hd_cbk（v3 不做結構重排，見 v3_eval）
    python eval_mv_cbk.py mvD7 --submit 0,4     另外用 wD=0、wN=4 產生正式題上傳檔（不上傳）
    python eval_mv_cbk.py mvD --submit 4,0      對帳：應該跟 submission_v9hd_cbk.csv 完全相同
向量檔：%AICUP_DATA%\\nv15\\<名稱>_v3.npz、<名稱>_test2.npz（mvD_*.npz 同格式）。
自測（留 n 盤）另用 lno_tool.py --mv-test2 ... --mv-v3 ...（那支以 v7 為基準，看差值）。
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from flib3 import B, NV, OUT, W7, dev_mask, load_v7, move_w, mv_cos, official, zrow  # noqa: E402

ODIR = os.path.join(OUT, "v9hd_cbk_test2")             # 88_v9hd_cbk.py 的輸出
T2 = os.path.join(B, "tests_v2", "x", "tests")
V3 = os.path.join(B, "bench", "v3_8001")
TOOLS = os.path.join(os.path.dirname(HERE), "tools")
SUB_BASE = os.path.join(os.environ.get("AICUP_OUT", r"C:\Users\User\Downloads\AICUP_圍棋玩家辨識"), "submission_v9hd_cbk.csv")
VER = None
WPOW, TAU1 = 0.0, 0.38
COMBOS = [(4, 0), (0, 3), (0, 4), (0, 6), (0, 8), (4, 2), (4, 4), (2, 4), (2, 6)]


def run(script, *args):
    r = subprocess.run([sys.executable, "-I", "-X", "utf8", "-W", "ignore", script, *args], capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        sys.exit(f"[錯誤] {os.path.basename(script)} 失敗：\n{r.stdout}\n{r.stderr}")


def save(d, name, S, qids, cids):
    os.makedirs(d, exist_ok=True)
    np.savez(os.path.join(d, f"scores_{name}.npz"), scores=S, question_ids=np.array(qids), candidate_ids=np.array(cids))


def v3_eval(name, work):
    p, C, base = load_v7()
    z = np.load(os.path.join(ODIR, "v3", "v7cbk", "scores_val.npz"))
    assert [str(x) for x in z["question_ids"]] == list(p.qids) and [str(x) for x in z["candidate_ids"]] == list(p.cids)
    cb = z["scores"].astype(np.float64)
    zn = np.load(os.path.join(NV, f"{name}_v3.npz"))
    N = zrow(mv_cos(zn, p.qids, p.cids, move_w(zn, "v3", WPOW))).astype(np.float64)
    dev = dev_mask(p)
    print(f"[v3] {name} 單獨：開發 {official(N, p.gold)[dev].mean():.4f}（D 單獨 {official(C['mv'], p.gold)[dev].mean():.4f}）；"
          f"每題第一名跟 D 相同 {np.mean(N.argmax(1) == C['mv'].argmax(1)):.3f}", flush=True)
    res = {}
    for wd, wn in COMBOS:
        tag = f"d{wd}_n{wn}"
        M = cb - W7["mv"] * C["mv"] + wd * C["mv"] + wn * N
        d = os.path.join(work, tag)
        save(d, "val", M, p.qids, p.cids)
        run(os.path.join(HERE, "67_add_hd.py"), "--scores", d, "--hd", os.path.join(ODIR, "v3", "hd"), "--out", d + "_hd", "--w", "0.5", "--splits", "val")
        # 結構重排第二版是照正式題的出題結構設計的，v3 的出題結構不同（重排後會掉到 0.672），所以 v3 只比到加 HD 為止
        res[(wd, wn)] = official(np.load(os.path.join(d + "_hd", "scores_val.npz"))["scores"].astype(float), p.gold)
    b = res[(4, 0)]
    print(f"[v3] 基準 v9hd_cbk 流程到加 HD 為止（D×4）：開發 {b[dev].mean():.4f}（應為 0.7844）", flush=True)
    for (wd, wn), s in res.items():
        if (wd, wn) == (4, 0):
            continue
        d = (s - b)[dev]
        print(f"  D×{wd} ＋ {name}×{wn}：開發 {s[dev].mean():.4f}（{d.mean():+.4f} ± {d.std() / np.sqrt(len(d)):.4f}）各折 "
              + " ".join(f"{(s - b)[p.fold == f].mean():+.4f}" for f in (0, 1, 2)) + "；"
              + " ".join(f"{m}盤 {(s - b)[dev & (p.ng == m)].mean():+.4f}" for m in (1, 2, 3, 5)), flush=True)


def submit(name, wd, wn, work):
    out_dir = os.path.join(work, "t2")
    for sp in ("public", "private"):
        z = np.load(os.path.join(ODIR, "v7cbk", f"scores_2_{sp}.npz"), allow_pickle=False)
        qids, cids = [str(x) for x in z["question_ids"]], [str(x) for x in z["candidate_ids"]]
        D = zrow(mv_cos(np.load(os.path.join(NV, "mvD_test2.npz")), qids, cids)).astype(np.float64)
        # 對帳：v5d 各成分 ＋ 4·D 要等於 v7score_test2（確認 D 成分算法與題目／候選人順序都對）
        parts = dict(np.load(os.path.join(B, "v2run", "v5dscore_test2", f"parts_2_{sp}.npz")))
        v7 = np.load(os.path.join(B, "v2run", "v7score_test2", f"scores_2_{sp}.npz"), allow_pickle=False)["scores"].astype(np.float64)
        err = np.abs(sum(w * parts[k] for k, w in W7.items() if k != "mv") + W7["mv"] * D - v7).max()
        assert err < 1e-3, f"D 成分對不上 v7score_test2（最大差 {err}）"
        zn = np.load(os.path.join(NV, f"{name}_test2.npz"))
        N = zrow(mv_cos(zn, qids, cids, move_w(zn, "test2", WPOW))).astype(np.float64)
        M = z["scores"].astype(np.float64) - W7["mv"] * D + wd * D + wn * N
        save(out_dir, f"2_{sp}", M, qids, cids)
        print(f"[正式題 {sp}] D 成分對帳最大差 {err:.1e}；v7 層第一名改變 {np.mean(M.argmax(1) != z['scores'].argmax(1)):.3f}", flush=True)
    run(os.path.join(HERE, "67_add_hd.py"), "--scores", out_dir, "--hd", os.path.join(OUT, "hd_term_test2"), "--out", out_dir + "_hd", "--w", "0.5")
    run(os.path.join(HERE, "rerank_structure_v2.py"), "--scores", out_dir + "_hd", "--tests", T2, "--out", out_dir + "_st", "--rho", "0.3", "--tau1", str(TAU1))
    # 11/18：檔名改用短版本號（--ver v14 → submission_v14.csv），對照表見 上傳版本.md
    sub = os.path.join(os.environ.get("AICUP_OUT", r"C:\Users\User\Downloads\AICUP_圍棋玩家辨識"), f"submission_{VER}.csv") if VER else os.path.join(os.environ.get("AICUP_OUT", r"C:\Users\User\Downloads\AICUP_圍棋玩家辨識"), f"submission_v9hd_cbk_{name}_d{wd}n{wn}.csv")
    run(os.path.join(TOOLS, "make_submission_v2.py"), "--old", os.path.join(B, "submit_check", "fused_auto.csv"), "--new-scores", out_dir + "_st",
        "--tests", T2, "--method", "none", "--out", sub)
    a, b = pd.read_csv(SUB_BASE, dtype=str), pd.read_csv(sub, dtype=str)
    cols = [f"top_{i}" for i in range(1, 6)]
    assert list(a.columns) == list(b.columns) and a["question_id"].tolist() == b["question_id"].tolist()
    diff = (a[cols] != b[cols]).any(axis=1)
    top1 = a["top_1"] != b["top_1"]
    print(f"→ {sub}\n  {len(b)} 列；跟 v9hd_cbk 不同 {int(diff.sum())} 列（前 800 列 {int(diff.iloc[:800].sum())}；第一名不同 {int(top1.sum())}）", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--submit", help="wD,wN，例如 0,4")
    ap.add_argument("--skip-v3", action="store_true")
    ap.add_argument("--ver", help="上傳檔的版本號，例如 v14（檔名 submission_v14.csv）")
    ap.add_argument("--wpow", type=float, default=0.0, help="新模型多盤平均依手數^wpow 加權（11/18 實驗 91；0 = 等權）")
    ap.add_argument("--tau1", type=float, default=0.38, help="結構重排 1 盤題溫度（11/18 重校為 0.427）")
    a = ap.parse_args()
    VER, WPOW, TAU1 = a.ver, a.wpow, a.tau1
    work = os.path.join(OUT, "eval_mv_cbk", a.name + (f"_w{a.wpow:g}" if a.wpow else "") + (f"_t{a.tau1:g}" if a.tau1 != 0.38 else ""))
    shutil.rmtree(work, ignore_errors=True)
    if not a.skip_v3:
        v3_eval(a.name, work)
    if a.submit:
        wd, wn = (float(x) for x in a.submit.split(","))
        submit(a.name, int(wd) if wd.is_integer() else wd, int(wn) if wn.is_integer() else wn, work)
