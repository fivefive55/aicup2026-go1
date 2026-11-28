"""把「題目 × 候選人」相似度矩陣轉成 Top-5，並可選擇 one-to-one 重排序。

背景：每一池是 400 題對 400 位候選人。如果每位候選人剛好是一題的正解（尚未證實），
那麼「一位候選人被很多題同時選為第一名」就是錯誤訊號。Sinkhorn 讓每一列、每一行的
機率都加總為 1，等於要求「每人大約只能被認領一次」，通常能明顯提高 Top-1。

先在本機驗證集上比較，再用 1 次 Public 上傳確認；兩邊都變好才採用。

1) 推論程式存下相似度（越大越像，例如 -L2 距離或 cosine），每一池一個檔：
       np.savez("scores_pub.npz", scores=S, question_ids=qids, candidate_ids=cids)

2) 在本機驗證集上挑方法與溫度：
       python tools/rerank.py scores_val.npz --answers local_val/answers_player.csv --sweep

3) 產生正式提交檔（public 與 private 兩個檔一起給，輸出 800 列）：
       python tools/rerank.py scores_pub.npz scores_priv.npz --method sinkhorn --temp 0.05 \
           --out submission_player.csv
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import topk_from_scores  # noqa: E402
from score import player_score  # noqa: E402


def standardize(scores):
    """把整個矩陣標準化，讓溫度參數在不同模型之間可以共用。"""
    return (scores - scores.mean()) / (scores.std() + 1e-12)


def sinkhorn(scores, temp=0.05, iters=50):
    """回傳近似雙隨機矩陣的 log 值（排序用，越大越好）。"""
    log_p = standardize(scores) / temp
    for _ in range(iters):
        log_p = log_p - np.logaddexp.reduce(log_p, axis=1, keepdims=True)
        log_p = log_p - np.logaddexp.reduce(log_p, axis=0, keepdims=True)
    return log_p


def hungarian_first(scores):
    """Top-1 用匈牙利演算法的一對一指派，其餘名次照原分數。"""
    from scipy.optimize import linear_sum_assignment

    rows, cols = linear_sum_assignment(-scores)
    boosted = scores.copy()
    boosted[rows, cols] = scores.max() + 1.0
    return boosted


def sinkhorn_marg(scores, col_mass, temp=0.05, iters=200, cap=False):
    """推廣的 Sinkhorn（最佳傳輸，Cuturi 2013）：每一列總和 1，每一欄總和 col_mass；
    cap=True 時每一欄「最多」col_mass（候選人可能沒有題目）。"""
    log_p = standardize(scores) / temp
    lc = np.log(col_mass)
    for _ in range(iters):
        log_p = log_p - np.logaddexp.reduce(log_p, axis=1, keepdims=True)
        excess = np.logaddexp.reduce(log_p, axis=0, keepdims=True) - lc
        log_p = log_p - (np.maximum(excess, 0) if cap else excess)
    return log_p


def collisions(scores):
    """結構偵測指標：第一、二名差距在中位數以上的「有把握」題目裡，有幾位候選人同時是 2 題以上的第一名。
    每人一題時這代表其中一題錯了，應該接近 0（正式測試 public / private 都是 0）；
    每人兩題的模擬題庫 137、每人 0–2 題 32（2026/11/07 壓力測試）。"""
    z = (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-12)
    top2 = np.sort(z, axis=1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    conf = margin >= np.median(margin)
    _, counts = np.unique(z.argmax(1)[conf], return_counts=True)
    return int((counts >= 2).sum())


def detect_structure(scores, max_collision_rate=0.10):
    """依題數、候選人數與撞號比例決定重排方式。回傳 (method, k, 說明)。
    撞號會因為「結構不是一人一題」而變多，但也會因為「題目變難、模型不準」而變多（2026/11/10 實測：
    每人一題的 n3 撞號 3、n1 撞號 24；每人 0–2 題 32；每人兩題 137）。所以題數 = 候選人數時預設一對一，
    只有撞號超過「有把握題目」的 10% 才放棄（n1 那種極難題放棄重排只差 2 題；結構真的不是一對一卻硬套會多錯 66 題）。
      題數 = 候選人數、撞號 ≤ 10%        → hung_sk（每人一題）
      題數 < 候選人數                     → cap1（每人最多一題：上限 1 的 Sinkhorn + 長方形匈牙利）
      題數 = k × 候選人數（k ≥ 2）         → k_each（每人 k 題：欄總和 k 的 Sinkhorn）
      題數 > 候選人數但不整除              → capk（每人最多 ceil(題數/人數) 題的 Sinkhorn，不做硬指派）
      其他（題數相同但撞號太多）           → none（結構不明，不重排）
    官方若公布結構，以官方為準（--method 直接指定）。"""
    nq, nc = scores.shape
    col = collisions(scores)
    n_conf = (nq + 1) // 2
    info = f"{nq} 題 / {nc} 位候選人，撞號 {col}（有把握的 {n_conf} 題中 {col / n_conf:.0%}）"
    if nq == nc:
        if col <= max_collision_rate * n_conf:
            return "hung_sk", 1, info + " → 每人一題：hung_sk"
        return "none", 1, info + " → 題數跟人數一樣但撞號太多，結構不明，不重排"
    if nq < nc:
        return "cap1", 1, info + " → 候選人比題目多、每人最多一題：cap1"
    if nq % nc == 0:
        k = nq // nc
        return "k_each", k, info + f" → 每人 {k} 題：k_each"
    k = -(-nq // nc)
    return "capk", k, info + f" → 題數不整除，每人最多 {k} 題：capk"


def rerank(scores, method, temp, k=1):
    if method == "none":
        return scores
    if method == "cap1":
        return hungarian_first(sinkhorn_marg(scores, 1.0, temp, cap=True))
    if method == "k_each":
        return sinkhorn_marg(scores, float(k), temp)
    if method == "capk":
        return sinkhorn_marg(scores, float(k), temp, cap=True)
    if method == "auto":
        m, kk, _ = detect_structure(scores)
        return rerank(scores, m, temp, kk)
    if method == "sinkhorn":
        return sinkhorn(scores, temp)
    if method == "hungarian":
        return hungarian_first(scores)
    if method == "hung_sk":
        # 第一名用嚴格一對一指派（在 Sinkhorn 機率上做），第 2–5 名照 Sinkhorn 機率。
        # 本機驗證：習慣統計 0.9831 → 0.9903；習慣 + 神經網路 0.9906 → 0.9938（都比單用 Sinkhorn 或匈牙利法好）
        return hungarian_first(sinkhorn(scores, temp))
    raise ValueError(method)


def load(path):
    z = np.load(path, allow_pickle=True)
    return z["scores"].astype(np.float64), [str(x) for x in z["question_ids"]], [str(x) for x in z["candidate_ids"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scores", nargs="+", help="一池一個 .npz（scores, question_ids, candidate_ids）")
    ap.add_argument("--method", choices=["none", "sinkhorn", "hungarian", "hung_sk", "cap1", "k_each", "capk", "auto"], default="none",
                    help="auto：每一池先偵測題目結構（detect_structure），再選 hung_sk / cap1 / k_each / none")
    ap.add_argument("--temp", type=float, default=0.05)
    ap.add_argument("--answers", help="有正解時印出分數（本機驗證集用）")
    ap.add_argument("--sweep", action="store_true", help="比較所有方法與一組溫度")
    ap.add_argument("--out", help="輸出提交檔路徑")
    args = ap.parse_args()

    pools = [load(p) for p in args.scores]
    for path, (scores, _, _) in zip(args.scores, pools):
        print(f"[結構偵測] {os.path.basename(path)}：{detect_structure(scores)[2]}")
    truth = None
    if args.answers:
        ans = pd.read_csv(args.answers, dtype=str)
        truth = dict(zip(ans["question_id"], ans["player_id"]))

    def run(method, temp):
        qids, tops = [], []
        for scores, q, c in pools:
            qids += q
            tops += topk_from_scores(rerank(scores, method, temp), c)
        return qids, tops

    def report(label, qids, tops):
        s, t1, t5 = player_score(tops, [truth[q] for q in qids])
        print(f"{label:<24} score={s:.4f}  Top-1={t1:.1%}  Top-5={t5:.1%}")

    if args.sweep:
        if truth is None:
            sys.exit("--sweep 需要 --answers")
        report("none", *run("none", 0))
        report("hungarian", *run("hungarian", 0))
        report("hung_sk temp=0.05", *run("hung_sk", 0.05))
        for t in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
            report(f"sinkhorn temp={t}", *run("sinkhorn", t))
        return

    qids, tops = run(args.method, args.temp)
    if truth is not None:
        report(f"{args.method}", qids, tops)
    if args.out:
        df = pd.DataFrame(tops, columns=[f"top_{i}" for i in range(1, 6)])
        df.insert(0, "question_id", qids)
        df.to_csv(args.out, index=False)
        print(f"已寫入 {args.out}（{len(df)} 列）。上傳前先檢查格式")


if __name__ == "__main__":
    main()
