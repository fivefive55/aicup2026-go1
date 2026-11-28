"""新增測試集第七版（2026/11/15）：score_v5 的各成分（--save-parts）＋可學習池化模型 D（約 5,400 位訓練玩家），重新配權重。
  S7 = 1·習慣 + 0.5·SEQ + 2·(KataGo resid PLDA + played PLDA) + 1·(分段 PLDA + 加權殘差 PLDA) + 4·zrow(可學習池化 cos)
- v3 開發折：0.7803（v5d 0.7452、v6A 0.7610；三折 +0.053／+0.021／+0.030 對 v5d）；兩折挑權重、第三折測 0.7759
- SEQ 降到 0.5：習慣、SEQ 在正式候選池較弱

    python tools/score_v7.py --parts V5_PARTS_DIR --mv mvemb.npz --splits 2_public 2_private --out DIR
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_v3 import index, nrm, zrow  # noqa: E402

W = {"hab": 1.0, "seq": 0.5, "res": 2.0, "ply": 2.0, "ph": 1.0, "rw": 1.0, "mv": 4.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True, help="score_v5.py --save-parts 的輸出資料夾（parts_<split>.npz、scores_<split>.npz）")
    ap.add_argument("--mv", required=True)
    ap.add_argument("--splits", nargs="+", default=["2_public", "2_private"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    z = np.load(args.mv)
    E = nrm(z["emb"].astype(np.float32))
    os.makedirs(args.out, exist_ok=True)
    for sp in args.splits:
        h = np.load(os.path.join(args.parts, f"scores_{sp}.npz"), allow_pickle=False)
        qids, cids = [str(x) for x in h["question_ids"]], [str(x) for x in h["candidate_ids"]]
        C = dict(np.load(os.path.join(args.parts, f"parts_{sp}.npz")))
        c_idx, q_idx = index(z, qids, cids)
        C["mv"] = zrow(nrm(np.stack([E[i].mean(0) for i in q_idx])) @ nrm(np.stack([E[i].mean(0) for i in c_idx])).T)
        S = sum(w * C[k] for k, w in W.items())
        np.savez(os.path.join(args.out, f"scores_{sp}.npz"), scores=S, question_ids=np.array(qids), candidate_ids=np.array(cids))
        print(f"{sp}：{len(qids)} 題 × {len(cids)} 位候選人", flush=True)


if __name__ == "__main__":
    main()
