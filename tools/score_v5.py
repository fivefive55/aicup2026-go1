"""新增測試集的第五版合併（2026/11/13）：score_v4 + 分段 PLDA + −log p 加權殘差 PLDA，PLDA 訓練玩家加到 4,444 人。
  S = zrow(習慣) + 2·zrow(SEQ) + 3·zrow(resid PLDA) + 3·zrow(played PLDA)
      + W_PH·[zrow(Σ段 zrow(resid 段 PLDA)) + zrow(Σ段 zrow(played 段 PLDA))]
      + W_RW·zrow(resid_w PLDA)
- 段：kata_dump 的三段（第 1–40／41–120／121+ 手）各自學 PLDA（k=128）；開局段只有約 20 手卻最有辨識力，全盤平均會把它稀釋
- resid_w：每手殘差以 −log p（這手有多出乎意料）加權平均（kata_dump2.py 才有），用有這個欄位的訓練玩家學 PLDA（k=128）
- 權重見 W_PH、W_RW；在 v3 評估池開發折上用「兩折挑、第三折測」選定（實驗紀錄_新題.md）

    python tools/score_v5.py --habit DIR --seq seq.npz --kata kata2.npz --kata-train a.npz b.npz ... --tests DIR --splits 2_public 2_private --out DIR
    （--kata 要用 kata_dump2.py 的輸出；--kata-train 裡沒有 resid_w 的檔只用在全盤／分段 PLDA）
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from habits import split_file  # noqa: E402
from plda import PLDA  # noqa: E402
from score_v3 import index, nrm, zrow  # noqa: E402

W_SEQ, W_RES, W_PLY = 2.0, 3.0, 3.0
W_PH, W_RW = 1.0, 1.0
K_ALL, K_PH, K_RW, ALPHA = 256, 128, 128, 0.1


def vec(z, key, phases=(0, 1, 2)):
    X = z[key].astype(np.float32)
    if X.ndim == 2:
        return nrm(X)
    w = z["cnt"].astype(np.float32)[:, list(phases)][..., None]
    return nrm((X[:, list(phases)] * w).sum(1) / np.maximum(w.sum(1), 1))


def load_train(paths, exclude):
    parts = [np.load(p) for p in paths]
    keep = [~np.isin(z["owner"], list(exclude)) for z in parts]
    cat = lambda f: np.concatenate([f(z)[k] for z, k in zip(parts, keep)])  # noqa: E731
    tr = {"owner": cat(lambda z: z["owner"]), "cnt": cat(lambda z: z["cnt"]),
          "resid": cat(lambda z: z["resid"]), "played": cat(lambda z: z["played"])}
    w = [(z, k) for z, k in zip(parts, keep) if "resid_w" in z.files]
    tw = {"owner": np.concatenate([z["owner"][k] for z, k in w]), "resid_w": np.concatenate([z["resid_w"][k] for z, k in w])}
    return tr, tw


def llr(model, Y, c_idx, q_idx):
    E = np.stack([Y[i].mean(0) for i in c_idx])
    T = np.stack([Y[i].mean(0) for i in q_idx])
    ne = np.array([len(i) for i in c_idx])
    nt = np.array([len(i) for i in q_idx])
    return np.concatenate([model.score(E, ne, T[s:s + 100], nt[s:s + 100]) for s in range(0, len(T), 100)])


def components(zk, tr, tw, c_idx, q_idx, cache):
    """KataGo 的各個 PLDA 分數（模型存在 cache，兩個 split 共用）。"""
    out = {}
    for f in ("resid", "played"):
        key = ("all", f)
        if key not in cache:
            cache[key] = PLDA(k=K_ALL, alpha=ALPHA).fit(vec(tr, f), tr["owner"])
        out[f] = llr(cache[key], cache[key].transform(vec(zk, f)), c_idx, q_idx)
        ph = []
        for k in range(3):
            key = (k, f)
            if key not in cache:
                ok = tr["cnt"][:, k] > 0
                cache[key] = PLDA(k=K_PH, alpha=ALPHA).fit(vec(tr, f, (k,))[ok], tr["owner"][ok])
            ph.append(zrow(llr(cache[key], cache[key].transform(vec(zk, f, (k,))), c_idx, q_idx)))
        out[f + "_ph"] = sum(ph)
    if ("rw",) not in cache:
        cache[("rw",)] = PLDA(k=K_RW, alpha=ALPHA).fit(nrm(tw["resid_w"].astype(np.float32)), tw["owner"])
    m = cache[("rw",)]
    out["resid_w"] = llr(m, m.transform(nrm(zk["resid_w"].astype(np.float32))), c_idx, q_idx)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--habit", required=True)
    ap.add_argument("--seq", required=True)
    ap.add_argument("--kata", required=True)
    ap.add_argument("--kata-train", nargs="+", required=True)
    ap.add_argument("--exclude", help="PLDA 訓練要排除的玩家（本機評估時給評估池的 holdout_players.txt）")
    ap.add_argument("--tests", required=True)
    ap.add_argument("--splits", nargs="+", default=["2_public", "2_private"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--save-parts", action="store_true", help="另存各成分（調權重用）")
    args = ap.parse_args()
    ex = set(open(args.exclude, encoding="utf-8").read().split()) if args.exclude else set()
    tr, tw = load_train(args.kata_train, ex)
    print(f"PLDA 訓練：全盤／分段 {len(set(tr['owner'])):,} 人；加權殘差 {len(set(tw['owner'])):,} 人", flush=True)
    zs, zk = np.load(args.seq), np.load(args.kata)
    cat = nrm(np.concatenate([nrm(zs[k].astype(np.float32)) for k in ("full", "crop", "open")], 1))
    cache = {}
    os.makedirs(args.out, exist_ok=True)
    for sp in args.splits:
        h = np.load(os.path.join(args.habit, f"scores_{sp}.npz"), allow_pickle=False)
        qids, cids = [str(x) for x in h["question_ids"]], [str(x) for x in h["candidate_ids"]]
        test = pd.read_csv(split_file(args.tests, "test", sp), dtype=str, usecols=["question_id"])
        assert set(test["question_id"]) == set(qids)
        sc, sq = index(zs, qids, cids)
        kc, kq = index(zk, qids, cids)
        seq = nrm(np.stack([cat[i].mean(0) for i in sq])) @ nrm(np.stack([cat[i].mean(0) for i in sc])).T
        c = components(zk, tr, tw, kc, kq, cache)
        parts = {"hab": zrow(h["scores"].astype(float)), "seq": zrow(seq), "res": zrow(c["resid"]), "ply": zrow(c["played"]),
                 "ph": zrow(c["resid_ph"]) + zrow(c["played_ph"]), "rw": zrow(c["resid_w"])}
        S = (parts["hab"] + W_SEQ * parts["seq"] + W_RES * parts["res"] + W_PLY * parts["ply"]
             + W_PH * parts["ph"] + W_RW * parts["rw"])
        np.savez(os.path.join(args.out, f"scores_{sp}.npz"), scores=S, question_ids=np.array(qids), candidate_ids=np.array(cids))
        if args.save_parts:
            np.savez(os.path.join(args.out, f"parts_{sp}.npz"), **parts)
        print(f"{sp}：{len(qids)} 題 × {len(cids)} 位候選人", flush=True)


if __name__ == "__main__":
    main()
