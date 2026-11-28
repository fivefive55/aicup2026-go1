"""第 3 步：建立候選人重心、比對查詢、產生提交檔（官方 notebook 第 4 節改寫）。

    # 正式測試（11/04 之後）：public + private → 800 列
    python pipeline/predict_player.py --weights player-trained-models/best_model.pth --tests tests

    # 本機驗證集：split 名稱為 val
    python pipeline/predict_player.py --weights ... --tests local_val --splits val --out sub_val.csv

除了提交檔，每個 split 另存 scores_{split}.npz（相似度矩陣與平均 embedding），
可以直接丟給 tools/rerank.py 做重排序，或把多個模型的分數集成。

預設行為與 baseline 相同（fp32、窗口 embedding 取平均、L2 距離）；--renorm 會在平均後
重新做 L2 normalize 並改用 cosine；--bf16 推論較快但數值與 baseline 略有差異。
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from parallel import ResilientPool  # noqa: E402
from utils import SGFParsePlayerIdentification  # noqa: E402

TOP_N = 5
_parser = None
# torch 只在主程式裡 import：Windows 的 worker 是 spawn 出來的，會重新執行這個檔案的最上層，
# 放在最上層的話每個 worker 都要載入一份 PyTorch + CUDA（記憶體多、worker 死掉重開時也慢）


def _init():
    global _parser
    _parser = SGFParsePlayerIdentification()


def sgf_windows(job):
    """(sgf, color) → (N, 17, 19, 19) uint8；解析失敗回傳 None。"""
    sgf, color = job
    try:
        feats = _parser.extract_features(sgf, str(color).lower(), mode="inference")
        return np.asarray(feats, dtype=np.uint8) if len(feats) else None
    except Exception:
        return None


def embed(model, arr, device, gpu_batch, bf16):
    import torch
    outs = []
    with torch.inference_mode():
        for i in range(0, len(arr), gpu_batch):
            x = torch.from_numpy(arr[i:i + gpu_batch]).to(device).float()
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16 and device.type == "cuda"):
                outs.append(model(x).float().cpu().numpy())
    return np.concatenate(outs)


def mean_embeddings(model, pool, jobs, keys, device, gpu_batch, chunk, bf16, label):
    """把同一個 key 的所有窗口 embedding 平均成一個向量。整個 chunk 一起送 GPU。"""
    sums, counts, t0 = {}, {}, time.time()
    for start in range(0, len(jobs), chunk):
        arrs = pool.map(sgf_windows, jobs[start:start + chunk])
        ok = [(k, a) for k, a in zip(keys[start:start + chunk], arrs) if a is not None]
        if ok:
            e = embed(model, np.concatenate([a for _, a in ok]), device, gpu_batch, bf16)
            pos = 0
            for k, a in ok:
                seg = e[pos:pos + len(a)]
                pos += len(a)
                sums[k] = sums.get(k, 0) + seg.sum(0)
                counts[k] = counts.get(k, 0) + len(seg)
        done = min(start + chunk, len(jobs))
        if done % (chunk * 20) == 0 or done == len(jobs):
            print(f"  {label} {done:,}/{len(jobs):,} 局  {time.time() - t0:.0f} 秒", flush=True)
    return {k: sums[k] / counts[k] for k in sums}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tests", default="tests")
    ap.add_argument("--splits", nargs="+", default=["public", "private"])
    ap.add_argument("--out", default="submission_player.csv")
    ap.add_argument("--scores-dir", default=".", help="scores_{split}.npz 的存放位置")
    ap.add_argument("--renorm", action="store_true", help="平均後重新 L2 normalize，改用 cosine")
    ap.add_argument("--nproc", type=int, default=min(4, max(1, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--gpu-batch", type=int, default=4096)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--bf16", action="store_true", help="推論用 bf16（較快，但與官方 baseline 的 fp32 結果略有差異）")
    args = ap.parse_args()

    import torch
    from network import GoPlayerResNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = GoPlayerResNet()
    net.load_state_dict(torch.load(args.weights, map_location="cpu"))
    net.eval().to(device)
    print(f"device {device} | weights {args.weights} | renorm {args.renorm} | bf16 {args.bf16}")

    rows = []
    os.makedirs(args.scores_dir, exist_ok=True)
    with ResilientPool(args.nproc, initializer=_init) as pool:
        for split in args.splits:  # 每一池各自獨立，候選庫不能混用
            print(f"=== {split} ===", flush=True)
            cand = pd.read_csv(os.path.join(args.tests, f"player_identification_candidates_{split}.csv"), dtype=str)
            cents = mean_embeddings(net, pool, list(zip(cand["sgf_content"], cand["color"])),
                                    list(cand["player_id"]), device, args.gpu_batch, args.chunk, args.bf16, "候選")
            names = sorted(cents)
            C = np.stack([cents[n] for n in names])

            test = pd.read_csv(os.path.join(args.tests, f"player_identification_test_{split}.csv"), dtype=str)
            jobs, keys = [], []
            for _, r in test.iterrows():
                for i in range(1, int(r["num_games"]) + 1):
                    if isinstance(r[f"sgf_{i}"], str) and r[f"sgf_{i}"].strip():
                        jobs.append((r[f"sgf_{i}"], r[f"color_{i}"]))
                        keys.append(r["question_id"])
            qmeans = mean_embeddings(net, pool, jobs, keys, device, args.gpu_batch, args.chunk, args.bf16, "查詢")
            qids = test["question_id"].tolist()
            Q = np.stack([qmeans.get(q, np.zeros(C.shape[1], np.float32)) for q in qids])
            missing = [q for q in qids if q not in qmeans]
            if missing:
                print(f"  [警告] {len(missing)} 題的棋譜全部解析失敗，例如 {missing[:3]}")

            if args.renorm:
                Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
                Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
                scores = Qn @ Cn.T
            else:
                scores = -np.linalg.norm(Q[:, None, :] - C[None, :, :], axis=2)

            np.savez(os.path.join(args.scores_dir, f"scores_{split}.npz"), scores=scores,
                     question_ids=np.array(qids), candidate_ids=np.array(names),
                     query_emb=Q, cand_emb=C)
            for qid, row in zip(qids, np.argsort(-scores, axis=1)[:, :TOP_N]):
                rows.append([qid] + [names[j] for j in row])
            print(f"  {split}：{len(qids)} 題、{len(names)} 位候選人，已存 scores_{split}.npz", flush=True)

    sub = pd.DataFrame(rows, columns=["question_id"] + [f"top_{i}" for i in range(1, TOP_N + 1)])
    sub.to_csv(args.out, index=False)
    print(f"寫出 {args.out}（{len(sub)} 列）")


if __name__ == "__main__":
    main()
