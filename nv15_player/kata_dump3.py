"""NV15：KataGo Human SL（b18c384nbt-humanv0）逐手「決策」特徵，段位未知的中繼資料、每手一次前向。
目標玩家每一手：
  實際落點的 log p、名次（比它機率高的點數）、策略熵、第一選擇機率、手數、執色
每盤（目標玩家的手，依手數分 3 段：1–40 / 41–120 / 121+）：
  played：實際落點的 trunk 特徵（384 維）平均
  resid ：實際落點 trunk − 策略加權的期望 trunk（= 這手偏離「一般人會下的地方」的方向）平均
python kata_dump.py OUT.npz CSV [CSV ...]   （環境變數 NPROC，預設 40；BATCH 預設 256）
"""
import datetime
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ref"))
sys.path.insert(0, HERE)
import humansl as H  # noqa: E402
from seq_dump import rows_of  # noqa: E402

PH = (40, 120)  # searchsorted(left)：手數 1–40 / 41–120 / 121+（11/13 查證：舊版邊界本來就對）
_feat = None


def _init(cfg):
    global _feat
    from features import Features
    _feat = Features(cfg, 19)


def job(a):
    sgf, color = a
    try:
        r = H.game_positions(sgf, str(color).upper()[:1], _feat)
    except Exception:
        return None
    if r is None:
        return None
    bins, globs, mpos, ist, plas, mno = r
    return bins, globs, mpos.astype(np.int16), plas.astype(np.int8), mno.astype(np.int16)


def meta_unknown():
    from board import Board
    from sgfmetadata import SGFMetadata
    m = SGFMetadata(inverseBRank=0, inverseWRank=0, bIsHuman=True, wIsHuman=True,
                    bRankIsUnknown=True, wRankIsUnknown=True, gameIsUnrated=False, gameRatednessIsUnknown=True,
                    tcIsUnknown=True, gameDate=datetime.date(2022, 6, 1), source=SGFMetadata.SOURCE_OGS)
    return np.stack([m.get_metadata_row(nextPlayer=p, boardArea=361) for p in (Board.BLACK, Board.WHITE)]).astype(np.float32)


def main():
    import torch
    from model_pytorch import ExtraOutputs
    out, paths = sys.argv[1], sys.argv[2:]
    rows = [r for p in paths for r in rows_of(p)]
    t0 = time.time()
    dev = torch.device("cuda")
    model = H.load(os.path.join(HERE, "models", "b18c384nbt-humanv0.ckpt"), dev)
    torch.backends.cudnn.benchmark = True
    metas = torch.from_numpy(meta_unknown()).to(dev)
    batch = int(os.environ.get("BATCH", "256"))
    print(f"{len(rows):,} 盤，來源 {paths}；batch {batch}", flush=True)

    G = len(rows)
    played = np.zeros((G, 3, 384), np.float32)
    resid = np.zeros((G, 3, 384), np.float32)
    cnt = np.zeros((G, 3), np.int32)
    rsq = np.zeros((G, 384), np.float32)   # 殘差逐維平方和（統計池化：mean + std，Snyder et al. ICASSP 2018）
    rwt = np.zeros((G, 384), np.float32)   # 以 −log p 加權的殘差和（越意外的手權重越大）
    wsum = np.zeros(G, np.float32)
    mv_game, mv_logp, mv_rank, mv_ent, mv_top, mv_no, mv_col = [], [], [], [], [], [], []
    mv_res, mv_ply = [], []   # kata_dump3：每一手的 resid / played（384 維 fp16），給可學習的池化用
    done_moves = 0

    def flush(items):
        nonlocal done_moves
        gi = np.concatenate([np.full(len(r[0]), g, np.int32) for g, r in items])
        bins = np.concatenate([r[0] for _, r in items])
        globs = np.concatenate([r[1] for _, r in items])
        mpos = np.concatenate([r[2] for _, r in items]).astype(np.int64)
        plas = np.concatenate([r[3] for _, r in items]).astype(np.int64)
        mno = np.concatenate([r[4] for _, r in items])
        for s in range(0, len(bins), batch):
            b = torch.as_tensor(bins[s:s + batch], dtype=torch.float32, device=dev)
            g = torch.as_tensor(globs[s:s + batch], dtype=torch.float32, device=dev)
            pl = torch.as_tensor(plas[s:s + batch], device=dev)
            mp = torch.as_tensor(mpos[s:s + batch], device=dev)
            eo = ExtraOutputs(["trunkfinal"])
            with torch.no_grad():
                o = model(b, g, input_meta=metas[pl], extra_outputs=eo)
                logits = model.postprocess_output(o)[0][0][:, 0, :].float()
                lp = torch.log_softmax(logits, 1)
                act = lp.gather(1, mp[:, None])[:, 0]
                rank = (lp > act[:, None]).sum(1)
                p = lp.exp()
                ent = -(p * lp.clamp(min=-50)).sum(1)
                top = p.max(1).values
                tr = eo.returned["trunkfinal"].float().flatten(2)          # (B,384,361)
                pb = p[:, :361] / p[:, :361].sum(1, keepdim=True).clamp(min=1e-9)
                exp_tr = torch.einsum("bcn,bn->bc", tr, pb)
                idx = mp.clamp(max=360)
                pt = tr.gather(2, idx[:, None, None].expand(-1, tr.shape[1], 1))[:, :, 0]
                rs = pt - exp_tr
            gg = gi[s:s + batch]
            ph = np.searchsorted(np.array(PH), mno[s:s + batch], side="left").clip(0, 2)
            np.add.at(played, (gg, ph), pt.cpu().numpy())
            np.add.at(resid, (gg, ph), rs.cpu().numpy())
            np.add.at(cnt, (gg, ph), 1)
            rsn = rs.cpu().numpy()
            np.add.at(rsq, gg, rsn ** 2)
            wt = (-act).clamp(min=0, max=10).cpu().numpy()
            np.add.at(rwt, gg, rsn * wt[:, None])
            np.add.at(wsum, gg, wt)
            mv_game.append(gg); mv_logp.append(act.cpu().numpy()); mv_rank.append(rank.cpu().numpy().astype(np.int16))
            mv_ent.append(ent.cpu().numpy()); mv_top.append(top.cpu().numpy()); mv_no.append(mno[s:s + batch])
            mv_col.append(plas[s:s + batch].astype(np.int8))
            mv_res.append(rs.half().cpu().numpy())
            mv_ply.append(pt.half().cpu().numpy())
        done_moves += len(bins)

    with open(os.path.join(HERE, "models", "kata_cfg.json")) as f:
        cfg = json.load(f)
    with Pool(int(os.environ.get("NPROC", "40")), initializer=_init, initargs=(cfg,)) as pool:
        items = []
        for i, r in enumerate(pool.imap(job, [(s, c) for _, _, c, s in rows], chunksize=2)):
            if r is not None:
                items.append((i, r))
            if sum(len(x[1][0]) for x in items) >= 4096 or i == G - 1:
                if items:
                    flush(items)
                items = []
            if (i + 1) % 500 == 0 or i == G - 1:
                el = time.time() - t0
                print(f"  {i + 1:,}/{G:,} 盤  {done_moves:,} 手  {done_moves / el:.0f} 手/秒  預估剩 {(G - i - 1) * el / (i + 1) / 60:.0f} 分", flush=True)
    c = np.maximum(cnt, 1)[..., None]
    ntot = np.maximum(cnt.sum(1), 1)[:, None]
    rmean = (resid.sum(1)) / ntot
    rstd = np.sqrt(np.maximum(rsq / ntot - rmean ** 2, 0))
    rw = rwt / np.maximum(wsum, 1e-6)[:, None]
    np.savez_compressed(out, owner=np.array([r[0] for r in rows]), kind=np.array([r[1] for r in rows]),
                        color=np.array([str(r[2]).upper()[:1] for r in rows]), cnt=cnt,
                        played=(played / c).astype(np.float16), resid=(resid / c).astype(np.float16),
                        resid_std=rstd.astype(np.float16), resid_w=rw.astype(np.float16),
                        mv_game=np.concatenate(mv_game), mv_logp=np.concatenate(mv_logp).astype(np.float16),
                        mv_rank=np.concatenate(mv_rank), mv_ent=np.concatenate(mv_ent).astype(np.float16),
                        mv_top=np.concatenate(mv_top).astype(np.float16), mv_no=np.concatenate(mv_no), mv_col=np.concatenate(mv_col))
    stem = out[:-4] if out.endswith(".npz") else out
    np.save(stem + "_mvres.npy", np.concatenate(mv_res))
    np.save(stem + "_mvply.npy", np.concatenate(mv_ply))
    print(f"完成 → {out}；{done_moves:,} 手；沒有手的盤 {(cnt.sum(1) == 0).sum()}；{time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
