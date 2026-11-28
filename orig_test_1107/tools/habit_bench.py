"""習慣統計的評估工具：在多份本機驗證集上比較不同的習慣組合，判斷改動是不是真的進步。

為什麼需要：Public 已經 1.0，看不出好壞；只用一份 400 題的驗證集又容易「剛好對這 400 題有效」。
做法：
  1. 每份驗證集把所有習慣（habits.ALL_FEATS）各自的分數矩陣算一次存起來（第一次比較久，之後直接讀）
  2. 每個組合 = 各習慣加權相加，分別算「不重排」與「hung_sk 重排」的官方分數
  3. 跟第一個組合（基準）逐題比較：變好幾題、變差幾題

驗證集分兩群：
  dev   用來試各種改動、挑權重
  hold  保留：只在決定採用前跑一次（--hold），確認在沒碰過的題目上也進步

    python tools/habit_bench.py --train training --dev bench/v2026 bench/v2027 bench/v2028 bench/s5 bench/s1000 \
        --hold bench/v2029 bench/v2030 --cache bench/cache \
        --variants "基準:open=1,hd=1,opp=1,own=1,len=1" "讓子分開:open_hd=1,hd=1,opp=1,own=1,len=1"
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import habits  # noqa: E402
from rerank import rerank  # noqa: E402


def cache_path(cache, d):
    return os.path.join(cache, os.path.basename(os.path.normpath(d)) + ".npz")


def build(job):
    """一份驗證集：所有習慣的分數矩陣 → cache。"""
    train, d, cache, per_file, names = job
    out = cache_path(cache, d)
    if os.path.exists(out):
        return d, "已有"
    t0 = time.time()
    with open(os.path.join(d, "holdout_players.txt"), encoding="utf-8") as f:
        holdout = set(f.read().split())
    bg = habits.background(train, holdout, per_file, 0, names)
    cand = pd.read_csv(os.path.join(d, "player_identification_candidates_val.csv"), dtype=str)
    test = pd.read_csv(os.path.join(d, "player_identification_test_val.csv"), dtype=str)
    S, qids, cids = habits.feature_scores(cand, test, bg, names)
    ans = pd.read_csv(os.path.join(d, "answers_player.csv"), dtype=str)
    truth = dict(zip(ans["question_id"], ans["player_id"]))
    gold = np.array([cids.index(truth[q]) for q in qids])
    ng = test.set_index("question_id")["num_games"].reindex(qids).to_numpy(dtype=int)
    np.savez(out + ".tmp.npz", gold=gold, num_games=ng, question_ids=np.array(qids),
             candidate_ids=np.array(cids), **{f"S_{n}": S[n] for n in names})
    os.replace(out + ".tmp.npz", out)
    return d, f"{time.time() - t0:.0f} 秒"


def per_question(M, gold):
    rank = (M > M[np.arange(len(M)), gold][:, None]).sum(1) + 1
    return np.where(rank <= 5, np.exp(-(rank - 1.0)), 0.0)


def evaluate(z, weights):
    S = sum(w * z[f"S_{n}"] for n, w in weights.items())
    gold = z["gold"]
    return per_question(S, gold), per_question(rerank(S, "hung_sk", 0.05), gold)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="training")
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--hold", nargs="*", default=[])
    ap.add_argument("--show-hold", action="store_true", help="也印出保留驗證集的結果（決定採用前才用）")
    ap.add_argument("--cache", default="bench_cache")
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--bg-per-file", type=int, default=12000)
    ap.add_argument("--feats", help="只算這些習慣（逗號分隔；預設全部）。換一個 cache 資料夾，免得跟算全部的混在一起")
    ap.add_argument("--variants", nargs="+", required=True, help="名稱:習慣=權重,...；第一個是基準")
    args = ap.parse_args()

    os.makedirs(args.cache, exist_ok=True)
    sets = args.dev + (args.hold if args.show_hold else [])
    names = args.feats.split(",") if args.feats else list(habits.ALL_FEATS)
    todo = [(args.train, d, args.cache, args.bg_per_file, names) for d in sets if not os.path.exists(cache_path(args.cache, d))]
    if todo:
        print(f"計算 {len(todo)} 份驗證集的習慣分數（第一次比較久）…", flush=True)
        with ProcessPoolExecutor(min(args.nproc, len(todo))) as ex:
            for d, msg in ex.map(build, todo):
                print(f"  {os.path.basename(d)}：{msg}", flush=True)

    data = {d: np.load(cache_path(args.cache, d), allow_pickle=False) for d in sets}
    variants = []
    for v in args.variants:
        name, _, spec = v.partition(":")
        variants.append((name, habits.parse_features(spec)))

    groups = [("dev", args.dev)] + ([("hold", args.hold)] if args.show_hold else [])
    for gname, dirs in groups:
        cols = [os.path.basename(os.path.normpath(d)) for d in dirs]
        print(f"\n=== {gname}（不重排 / hung_sk），逐題比較是對第一個組合 ===")
        print(f"{'組合':<16}" + "".join(f"{c:>17}" for c in cols) + f"{'合計':>17}   變好/變差（不重排）")
        base = None
        for name, w in variants:
            res = [evaluate(data[d], w) for d in dirs]
            none_all = np.concatenate([r[0] for r in res])
            hs_all = np.concatenate([r[1] for r in res])
            cells = "".join(f"{r[0].mean():>8.4f}/{r[1].mean():<8.4f}" for r in res)
            if base is None:
                base, cmp = none_all, ""
            else:
                cmp = f"   +{(none_all > base + 1e-9).sum()} / -{(none_all < base - 1e-9).sum()}"
            print(f"{name:<16}{cells}{none_all.mean():>8.4f}/{hs_all.mean():<8.4f}{cmp}", flush=True)
        # 5 盤題目單獨看（錯誤集中在這裡）
        print(f"{'（只看 5 盤題目）':<16}", end="")
        for name, w in variants:
            res = [(evaluate(data[d], w)[0], data[d]["num_games"]) for d in dirs]
            s5 = np.concatenate([r[0][r[1] == 5] for r in res])
            print(f"  {name} {s5.mean():.4f}", end="")
        print()


if __name__ == "__main__":
    main()
