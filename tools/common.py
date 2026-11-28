"""共用工具：讀取官方 CSV、解析 SGF 標頭與落子。

只依賴 pandas / numpy，不需要 GPU。
"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

# Windows 主控台 (cp950) 印不出某些字時改成 ? 而不是整支程式當掉
sys.stdout.reconfigure(errors="replace")

RANKS = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
RANK_TO_IDX = {r: i for i, r in enumerate(RANKS)}

# 官方 tests/ 目錄的檔名（以 AIdea 資料頁與 AILAB-NDHU/AICup-2026-Tutorial README 為準）；
# orig_test_1107/tools/make_local_val.py 產生的本機驗證集用同樣的命名，split 為 val
TEST_FILES = {
    "rank": "rank_prediction_test_{split}.csv",
    "player": "player_identification_test_{split}.csv",
    "candidates": "player_identification_candidates_{split}.csv",
}
SPLITS = ("public", "private")

_PROP_RE = re.compile(r"([A-Z]{1,2})\[((?:[^\]\\]|\\.)*)\]")
_MOVE_RE = re.compile(r";\s*([BW])\[([a-s]{2})?\]")


def load_training(train_dir, usecols=None):
    """讀取 training/train_*.csv（10 檔）並合併。"""
    paths = sorted(glob.glob(os.path.join(train_dir, "train_*.csv")))
    if not paths:
        raise FileNotFoundError(f"找不到 {train_dir}/train_*.csv")
    frames = []
    for p in paths:
        df = pd.read_csv(p, usecols=usecols, dtype=str)
        if "rank" not in df.columns and (usecols is None or "rank" in usecols):
            df["rank"] = os.path.basename(p)[len("train_"):-len(".csv")]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_tests(tests_dir, kind, splits=SPLITS):
    """kind: 'rank' | 'player' | 'candidates'。依 splits 順序串接，並加上 split 欄位。"""
    frames = []
    for split in splits:
        path = os.path.join(tests_dir, TEST_FILES[kind].format(split=split))
        if os.path.exists(path):
            frames.append(pd.read_csv(path, dtype=str).assign(split=split))
    if not frames:
        raise FileNotFoundError(f"{tests_dir} 裡沒有 {kind} 的測試檔（splits={list(splits)}）")
    return pd.concat(frames, ignore_index=True)


def root_props(sgf):
    """回傳根節點屬性 dict，例如 {'KM': '7.5', 'RU': 'Japanese'}。"""
    start = sgf.find(";")
    end = sgf.find(";", start + 1)
    root = sgf[start + 1:end if end != -1 else len(sgf)]
    return {k: v for k, v in _PROP_RE.findall(root)}


def moves(sgf):
    """回傳 [(color, (x, y) or None), ...]；None 表示 pass。x、y 皆為 0–18。"""
    out = []
    for color, coord in _MOVE_RE.findall(sgf):
        if coord:
            out.append((color, (ord(coord[0]) - 97, ord(coord[1]) - 97)))
        else:
            out.append((color, None))
    return out


def query_games(row):
    """把測試題（寬表格的一列）展開成 [(sgf, color), ...]。"""
    n = int(row["num_games"])
    return [(row[f"sgf_{i}"], row[f"color_{i}"]) for i in range(1, n + 1)]


def topk_from_scores(scores, candidate_ids, k=5):
    """scores: (Q, C)，越大越相似。回傳每題前 k 名的 candidate id。"""
    idx = np.argsort(-scores, axis=1)[:, :k]
    return [[candidate_ids[j] for j in row] for row in idx]
