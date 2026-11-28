"""用連續片段神經網路（seq_model.py）對題目打分：輸出格式跟 predict_player.py 一樣（scores_{split}.npz），
可以直接給 tools/fuse.py、tools/rerank.py。

    python pipeline/predict_seq.py --weights seq/model/final.pth --tests local_val --splits val --scores-dir seq/scores/local_val

每盤棋整盤送進模型（跟論文一樣，推論時不切段）→ 一盤一個向量（已正規化）；
候選人 = 他 100 盤的平均，題目 = 題目幾盤的平均；分數 = cosine。
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from parallel import ResilientPool  # noqa: E402
from predict_player import _init, sgf_windows  # noqa: E402  （worker 不會載入 torch）

TOP_N = 5


def game_vectors(model, pool, jobs, device, chunk, label):
    """每盤一個向量；解析失敗的盤回傳 None。"""
    from train_seq import embed_games
    out, t0 = [None] * len(jobs), time.time()
    for start in range(0, len(jobs), chunk):
        arrs = pool.map(sgf_windows, jobs[start:start + chunk])
        ok = [i for i, a in enumerate(arrs) if a is not None]
        if ok:
            e = embed_games(model, [arrs[i] for i in ok], device)
            for i, v in zip(ok, e):
                out[start + i] = v
        done = min(start + chunk, len(jobs))
        if done % (chunk * 20) == 0 or done == len(jobs):
            print(f"  {label} {done:,}/{len(jobs):,} 局  {time.time() - t0:.0f} 秒", flush=True)
    return out


def mean_by(keys, vecs, dim):
    sums, cnt = {}, {}
    for k, v in zip(keys, vecs):
        if v is None:
            continue
        sums[k] = sums.get(k, 0) + v
        cnt[k] = cnt.get(k, 0) + 1
    return {k: sums[k] / cnt[k] for k in sums}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tests", default="tests")
    ap.add_argument("--splits", nargs="+", default=["public", "private"])
    ap.add_argument("--out", help="順便寫一份前 5 名的 csv（不重排）")
    ap.add_argument("--scores-dir", required=True)
    ap.add_argument("--nproc", type=int, default=min(4, max(1, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--chunk", type=int, default=256)
    args = ap.parse_args()

    import torch
    from seq_model import GameEncoder

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GameEncoder()
    model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    model.eval().to(device)
    print(f"device {device} | weights {args.weights}", flush=True)

    os.makedirs(args.scores_dir, exist_ok=True)
    rows = []
    with ResilientPool(args.nproc, initializer=_init) as pool:
        for split in args.splits:
            print(f"=== {split} ===", flush=True)
            cand = pd.read_csv(os.path.join(args.tests, f"player_identification_candidates_{split}.csv"), dtype=str)
            cv = game_vectors(model, pool, list(zip(cand["sgf_content"], cand["color"])), device, args.chunk, "候選")
            cents = mean_by(list(cand["player_id"]), cv, None)
            names = sorted(cents)
            C = np.stack([cents[n] for n in names])

            test = pd.read_csv(os.path.join(args.tests, f"player_identification_test_{split}.csv"), dtype=str)
            jobs, keys = [], []
            for _, r in test.iterrows():
                for i in range(1, int(r["num_games"]) + 1):
                    if isinstance(r[f"sgf_{i}"], str) and r[f"sgf_{i}"].strip():
                        jobs.append((r[f"sgf_{i}"], r[f"color_{i}"]))
                        keys.append(r["question_id"])
            qmeans = mean_by(keys, game_vectors(model, pool, jobs, device, args.chunk, "題目"), None)
            qids = test["question_id"].tolist()
            Q = np.stack([qmeans.get(q, np.zeros(C.shape[1], np.float32)) for q in qids])
            missing = [q for q in qids if q not in qmeans]
            if missing:
                print(f"  [警告] {len(missing)} 題的棋譜全部解析失敗，例如 {missing[:3]}", flush=True)

            Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
            Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
            scores = Qn @ Cn.T
            np.savez(os.path.join(args.scores_dir, f"scores_{split}.npz"), scores=scores,
                     question_ids=np.array(qids), candidate_ids=np.array(names), query_emb=Q, cand_emb=C)
            for qid, row in zip(qids, np.argsort(-scores, axis=1)[:, :TOP_N]):
                rows.append([qid] + [names[j] for j in row])
            print(f"  {split}：{len(qids)} 題、{len(names)} 位候選人，已存 scores_{split}.npz", flush=True)

    if args.out:
        pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, TOP_N + 1)]).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
