"""實驗 82：把每盤棋的新舊習慣 token 計數抽出來存檔，給習慣分支 cbk 計分用（86、87、88、conf8/10/13 讀）。
  games_v3.pkl     v3 池：候選盤（cand）＋真題的題目盤（query）
  games_pub2.pkl、games_priv2.pkl   正式新題兩池的候選盤（留 n 盤自測用；不讀題目檔）
  bg.pkl           新特徵的全體分布：訓練資料每個等級檔、每種執色各抽 PER 盤；official = 全部、v3 = 排除 v3 的 holdout 玩家
（現有六種習慣的全體分布沿用 fable\\habit_bg_{official,v3}.pkl。）
    python 82_hab6_extract.py [PER=4000] [NPROC=12]   → %AICUP_DATA%\\fable\\hab6\\"""
import glob
import os
import pickle
import sys
import time
from collections import Counter
from multiprocessing import Pool

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hab6  # noqa: E402

B = os.environ.get("AICUP_DATA", r"C:\aicup_work\aicup_go")
OUT = os.path.join(B, "fable", "hab6")
SRC = {"pub2": B + r"\tests_v2\x\tests\player_identification_candidates2_public.csv",
       "priv2": B + r"\tests_v2\x\tests\player_identification_candidates2_private.csv",
       "v3": B + r"\bench\v3_8001\player_identification_candidates_val.csv"}


def job(a):
    return hab6.game_counters(a[0], a[1], True)


def job_bg(chunk):
    """chunk：[(sgf, 執色, 是否 holdout)] → 兩份 (cnt, tot)。"""
    res = [({n: Counter() for n in hab6.NEW}, Counter()) for _ in range(2)]
    for s, me, ho in chunk:
        f = hab6.tokens(s, me)
        for k in ((0, 1) if not ho else (0,)):
            for n, t in f.items():
                res[k][0][n].update(t)
                res[k][1][n] += len(t)
    return res


if __name__ == "__main__":
    per = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    nproc = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with Pool(nproc) as pool:
        for name, csv in SRC.items():
            cand = pd.read_csv(csv, dtype=str, keep_default_na=False)
            d = {"cand_owner": cand["player_id"].tolist(), "cand_color": cand["color"].tolist()}
            d["cand"] = pool.map(job, list(zip(cand["sgf_content"], cand["color"])), chunksize=50)
            if name == "v3":
                test = pd.read_csv(os.path.join(B, "bench", "v3_8001", "player_identification_test_val.csv"), dtype=str, keep_default_na=False)
                qo, qs = [], []
                for _, r in test.iterrows():
                    for i in range(1, int(r["num_games"]) + 1):
                        if r[f"sgf_{i}"].strip():
                            qo.append(r["question_id"])
                            qs.append((r[f"sgf_{i}"], r[f"color_{i}"] or "B"))
                d["query_owner"] = qo
                d["query"] = pool.map(job, qs, chunksize=50)
            pickle.dump(d, open(os.path.join(OUT, f"games_{name}.pkl"), "wb"))
            print(f"[{name}] 候選盤 {len(d['cand']):,}" + (f"、題目盤 {len(d['query']):,}" if "query" in d else "") + f"；累計 {time.time() - t0:.0f} 秒", flush=True)
        holdout = set(open(os.path.join(B, "bench", "v3_8001", "holdout_players.txt"), encoding="utf-8").read().split())
        items = []
        for f in sorted(glob.glob(os.path.join(B, "v11", "training", "train_*.csv"))):
            dd = pd.read_csv(f, usecols=["player_id", "color", "sgf_content"], dtype=str)
            for col in ("B", "W"):
                dc = dd[dd["color"] == col]
                dc = dc.sample(n=min(per, len(dc)), random_state=0)
                items += [(s, col, p in holdout) for s, p in zip(dc["sgf_content"], dc["player_id"])]
        print(f"全體分布：{len(items):,} 盤（其中 v3 holdout 玩家的 {sum(x[2] for x in items):,} 盤）", flush=True)
        chunks = [items[i:i + 200] for i in range(0, len(items), 200)]
        tot = [({n: Counter() for n in hab6.NEW}, Counter()) for _ in range(2)]
        for res in pool.imap_unordered(job_bg, chunks):
            for k in range(2):
                for n in hab6.NEW:
                    tot[k][0][n].update(res[k][0][n])
                tot[k][1].update(res[k][1])
        pickle.dump({"official": tot[0], "v3": tot[1]}, open(os.path.join(OUT, "bg.pkl"), "wb"))
        print("全體分布 token 種類：" + "、".join(f"{n} {len(tot[0][0][n]):,}（共 {tot[0][1][n]:,}）" for n in hab6.NEW) + f"；總時間 {time.time() - t0:.0f} 秒", flush=True)
