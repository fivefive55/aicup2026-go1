"""v3 評估池的共用工具：載入每盤向量、組候選人 / 題目、官方分數、按折報告。"""
import os

import numpy as np
import pandas as pd

BASE = os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go")


def official(M, gold):
    """官方分數；同分時用「隨機排序」的期望值（正式提交的 top-5 也是任意破同分）。"""
    g = M[np.arange(len(M)), gold][:, None]
    gt = (M > g).sum(1)
    tie = (M == g).sum(1) - 1
    w = np.exp(-np.arange(5.0))
    out = np.zeros(len(M))
    for i, (a, t) in enumerate(zip(gt, tie)):
        r = np.arange(a, a + t + 1)
        out[i] = np.where(r < 5, w[np.minimum(r, 4)], 0.0).mean()
    return out


def zrow(M):
    return (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-12)


def nrm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class Pool:
    """bench：bench 資料夾名；npz：每盤向量檔（seq_dump / kata_dump 的輸出）。"""

    def __init__(self, bench, npz=None):
        d = os.path.join(BASE, "bench", bench)
        ans = pd.read_csv(os.path.join(d, "answers_player.csv"), dtype=str)
        self.ans = ans
        self.qids = ans["question_id"].tolist()
        cand = pd.read_csv(os.path.join(d, "player_identification_candidates_val.csv"), dtype=str, usecols=["player_id"])
        self.cids = sorted(cand["player_id"].unique())
        ci = {c: i for i, c in enumerate(self.cids)}
        self.gold = np.array([ci[p] for p in ans["player_id"]])
        self.ng = ans["num_games"].astype(int).to_numpy() if "num_games" in ans else None
        self.fold = ans["fold"].astype(int).to_numpy() if "fold" in ans else np.zeros(len(ans), int)
        if npz:
            self.z = np.load(npz)
            own = self.z["owner"]
            kind = self.z["kind"]
            self.c_idx = [np.where((own == c) & (kind == "cand"))[0] for c in self.cids]
            self.q_idx = [np.where((own == q) & (kind == "query"))[0] for q in self.qids]
            self.color = self.z["color"]

    def load_scores(self, path):
        z = np.load(path, allow_pickle=False)
        nq, nc = [str(x) for x in z["question_ids"]], [str(x) for x in z["candidate_ids"]]
        return z["scores"][np.ix_([nq.index(q) for q in self.qids], [nc.index(c) for c in self.cids])].astype(float)

    def report(self, name, S, folds=(0, 1, 2), base=None):
        s = official(S, self.gold)
        m = np.isin(self.fold, folds)
        per = [s[self.fold == f].mean() for f in folds]
        line = f"{name:<34} 開發 {s[m].mean():.4f}  折 " + " ".join(f"{x:.3f}" for x in per)
        if self.ng is not None:
            line += "  |" + " ".join(f"{n}盤 {s[m & (self.ng == n)].mean():.3f}" for n in (1, 2, 3, 5))
        if base is not None:
            b = official(base, self.gold)
            d = [(s - b)[self.fold == f].mean() for f in folds]
            line += f"  | Δ {(s - b)[m].mean():+.4f}（各折 " + " ".join(f"{x:+.3f}" for x in d) + "）"
        print(line, flush=True)
        return s
