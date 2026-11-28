"""第 1 步：抽取訓練特徵（官方 player-identification.ipynb 第 1 節改寫）。

跟 notebook 相同的輸出格式：每局一個 {rank}_{game_id}.npy.gz（該局目標玩家每一手的
(17,19,19) 窗口），外加 player_index.json（player_id → 局 key 清單）。
差別：
  * Windows / macOS 也能用多進程（worker 函式放在模組層級，不依賴 fork）
  * --holdout-dir 自動排除本機驗證集用到的玩家 / 棋局
  * 中斷後重跑會跳過「讀得出來」的既有檔案；當機時寫壞的檔案會被偵測並重抽
  * --limit-players 隨機只抽一部分玩家，用來快速驗證流程

    python pipeline/extract_features.py --train training --holdout-dir local_val
"""
import argparse
import gzip
import json
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from parallel import ResilientPool  # noqa: E402
from utils import SGFParsePlayerIdentification  # noqa: E402

BATCH = 4096  # 每批送進進程池的局數；worker 死掉時只重做這一批

_parser = None
_feat_dir = None


def _init(feat_dir):
    global _parser, _feat_dir
    _parser = SGFParsePlayerIdentification()
    _feat_dir = feat_dir


def is_valid_feature(path):
    """完整解壓一次並檢查形狀。電腦當機時，檔名可能已寫入但內容沒有，只看大小會被騙。"""
    try:
        with gzip.open(path, "rb") as f:
            arr = np.load(f)
        return arr.ndim == 4 and len(arr) > 0 and arr.shape[1:] == (17, 19, 19)
    except (OSError, EOFError, ValueError, zlib.error):
        return False


def _extract(job):
    """job = (player_id, key, sgf, color) → (player_id, key, 'new' | 'kept' | 'repaired') 或 None（解析失敗）。"""
    player_id, key, sgf, color = job
    path = os.path.join(_feat_dir, key + ".npy.gz")
    status = "new"
    if os.path.exists(path):
        if is_valid_feature(path):
            return player_id, key, "kept"
        status = "repaired"
    try:
        windows = _parser.extract_features(sgf, str(color).lower(), mode="inference")
    except Exception:
        return None
    if not len(windows):
        return None
    tmp = path + ".tmp"
    try:
        with gzip.open(tmp, "wb", compresslevel=6) as f:
            np.save(f, np.asarray(windows, dtype=np.uint8))
        os.replace(tmp, path)  # 寫完才改名，程式中斷時不會留下寫一半的檔
    except OSError:
        return None  # 例如檔案暫時被防毒鎖住；算成失敗，重跑時會補抽
    return player_id, key, status


def read_lines(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="training")
    ap.add_argument("--out", default="player-features")
    ap.add_argument("--index", default="player_index.json")
    ap.add_argument("--holdout-dir", help="make_local_val.py 的輸出資料夾；其中的玩家 / 棋局不會進訓練")
    ap.add_argument("--min-games", type=int, default=2)
    # 預設只用 4 個進程：每個進程會吃滿一個核心，全核心滿載曾讓 i7-14700K（舊 BIOS）藍色畫面
    ap.add_argument("--nproc", type=int, default=min(4, max(1, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--limit-players", type=int, help="只抽前 N 位玩家（快速驗證流程用）")
    args = ap.parse_args()

    paths = sorted(p for p in os.listdir(args.train) if p.startswith("train_") and p.endswith(".csv"))
    df = pd.concat([pd.read_csv(os.path.join(args.train, p), dtype=str) for p in paths], ignore_index=True)
    df["key"] = df["rank"] + "_" + df["game_id"]

    if args.holdout_dir:
        players = read_lines(os.path.join(args.holdout_dir, "holdout_players.txt"))
        games = read_lines(os.path.join(args.holdout_dir, "holdout_games.txt"))
        before = len(df)
        df = df[~df["player_id"].isin(players) & ~df["key"].isin(games)]
        print(f"排除本機驗證集：{before - len(df):,} 局（玩家 {len(players)}、棋局 {len(games):,}）")

    counts = df["player_id"].value_counts()
    keep = counts[counts >= args.min_games].index
    if args.limit_players:
        keep = np.random.default_rng(0).choice(keep.to_numpy(), size=min(args.limit_players, len(keep)),
                                               replace=False)
    df = df[df["player_id"].isin(set(keep))].reset_index(drop=True)
    print(f"要抽取 {len(df):,} 局 / {len(keep):,} 位玩家，{args.nproc} 個進程", flush=True)

    os.makedirs(args.out, exist_ok=True)
    jobs = list(zip(df["player_id"], df["key"], df["sgf_content"], df["color"]))
    del df, counts  # 只留 jobs，釋放 DataFrame 佔的記憶體
    index, bad, t0, next_report = {}, 0, time.time(), 20000
    status = {"new": 0, "kept": 0, "repaired": 0}
    with ResilientPool(args.nproc, initializer=_init, initargs=(args.out,)) as pool:
        for start in range(0, len(jobs), BATCH):
            for res in pool.map(_extract, jobs[start:start + BATCH], chunksize=64):
                if res is None:
                    bad += 1
                else:
                    index.setdefault(res[0], []).append(res[1])
                    status[res[2]] += 1
            done = min(start + BATCH, len(jobs))
            if done >= next_report or done == len(jobs):
                next_report += 20000
                el = time.time() - t0
                print(f"  {done:,}/{len(jobs):,} 局  {el / 60:.1f} 分  預估剩 {(len(jobs) - done) * el / done / 60:.0f} 分",
                      flush=True)
    if pool.restarts:
        print(f"期間有 {pool.restarts} 次 worker 意外結束，已自動重做；這台電腦在高負載下不穩定。")

    print("收尾：寫索引、抽樣檢查檔案大小…", flush=True)
    usable = {pid: sorted(ks) for pid, ks in index.items() if len(ks) >= args.min_games}
    with open(args.index, "w", encoding="utf-8") as f:
        json.dump(usable, f)

    # 逐一讀 80 萬個檔的大小在 Windows 上要好幾分鐘，抽樣 5,000 個就足以判斷有沒有空檔
    keys = [k for ks in usable.values() for k in ks]
    sample = np.random.default_rng(0).choice(len(keys), size=min(5000, len(keys)), replace=False)
    avg = float(np.mean([os.path.getsize(os.path.join(args.out, keys[i] + ".npy.gz")) for i in sample]))
    print(f"完成：{len(keys):,} 個檔、估計 {avg * len(keys) / 1e9:.1f} GB、平均 {avg / 1024:.1f} KB；"
          f"解析失敗 {bad}；索引 {len(usable):,} 位玩家 → {args.index}")
    print(f"本次新抽 {status['new']:,}、沿用既有 {status['kept']:,}、壞檔重抽 {status['repaired']:,}")
    if avg < 2048:
        sys.exit("平均檔案太小，判定為空檔，請檢查")


if __name__ == "__main__":
    main()
