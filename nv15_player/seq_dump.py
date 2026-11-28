"""NV15：序列模型（final.pth）每盤向量。一次前向的逐手編碼，同時算三種盤向量：
  full：整盤送進 Transformer（跟目前推論一樣）
  crop：每 32 手一段各自送進去、各段向量（已正規化）平均（跟訓練一樣的長度）
  open：第一段（開局 32 手）
另存每盤的窗口數、執色、HD、擁有者（候選 player_id 或題目 question_id）、種類（cand / query / train）。
輸入 CSV 兩種格式：候選格式（player_id, sgf_content, color）或題目格式（question_id, num_games, sgf_i, color_i）。
python seq_dump.py OUT.npz CSV [CSV ...]   （環境變數 NPROC 預設 40）
"""
import os
import re
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "pipeline"))
HD = re.compile(r"HD\[(\d+)\]")
L_CROP = 32
_parser = None


def _init():
    global _parser
    from utils import SGFParsePlayerIdentification
    _parser = SGFParsePlayerIdentification()


def windows(job):
    sgf, color = job
    try:
        f = _parser.extract_features(sgf, str(color).lower(), mode="inference")
        return np.asarray(f, dtype=np.uint8) if len(f) else None
    except Exception:
        return None


def rows_of(path):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = []
    if "question_id" in d.columns:
        for _, r in d.iterrows():
            for i in range(1, int(r["num_games"]) + 1):
                if r[f"sgf_{i}"].strip():
                    out.append((r["question_id"], "query", r[f"color_{i}"], r[f"sgf_{i}"]))
    else:
        kind = "train" if "rank" in d.columns else "cand"
        for p, s, c in zip(d["player_id"], d["sgf_content"], d["color"]):
            out.append((p, kind, c, s))
    return out


def encode(model, games, device):
    """games：list of (n,17,19,19) uint8 → full, crop, open 三個 (G,512)。"""
    import torch
    import torch.nn.functional as F
    n = [len(g) for g in games]
    flat = torch.from_numpy(np.concatenate(games)).to(device).float()
    with torch.inference_mode():
        v = torch.cat([model.move(flat[i:i + 4096]) for i in range(0, len(flat), 4096)])
        toks = torch.split(v, n)

        def run(seqs, starts):
            L = max(len(s) for s in seqs)
            G = len(seqs)
            tok = torch.zeros(G, L, v.shape[1], device=device)
            mask = torch.zeros(G, L, dtype=torch.bool, device=device)
            pos = torch.zeros(G, L, dtype=torch.long, device=device)
            for j, (s, st) in enumerate(zip(seqs, starts)):
                tok[j, :len(s)] = s
                mask[j, :len(s)] = True
                pos[j, :len(s)] = torch.arange(st, st + len(s), device=device)
            h = model.proj(tok) + model.pe[pos.clamp(max=model.pe.shape[0] - 1)]
            h = model.encoder(h, src_key_padding_mask=~mask)
            h = model.norm(h)
            m = mask.unsqueeze(-1).float()
            h = (h * m).sum(1) / m.sum(1).clamp(min=1)
            return F.normalize(model.head(h), dim=-1)

        full = run([t[:512] for t in toks], [0] * len(toks))
        segs, owner, starts = [], [], []
        for gi, t in enumerate(toks):
            for s in range(0, len(t), L_CROP):
                seg = t[s:s + L_CROP]
                if len(seg) >= 8 or s == 0:
                    segs.append(seg)
                    owner.append(gi)
                    starts.append(s)
        ce = run(segs, starts)
        owner = torch.tensor(owner, device=device)
        crop = torch.zeros(len(games), ce.shape[1], device=device).index_add_(0, owner, ce)
        crop = crop / torch.bincount(owner, minlength=len(games)).clamp(min=1)[:, None].float()
        first = torch.tensor([starts[i] == 0 for i in range(len(starts))], device=device)
        opn = torch.zeros_like(crop)
        opn[owner[first]] = ce[first]
    return full.cpu().numpy(), crop.cpu().numpy(), opn.cpu().numpy()


def main():
    import torch
    from seq_model import GameEncoder
    out, paths = sys.argv[1], sys.argv[2:]
    rows = [r for p in paths for r in rows_of(p)]
    t0 = time.time()
    print(f"{len(rows):,} 盤，來源 {paths}", flush=True)
    dev = torch.device("cuda")
    model = GameEncoder()
    model.load_state_dict(torch.load(os.path.join(HERE, "models", "seq_final.pth"), map_location="cpu"))
    model.eval().to(dev)
    D = 512
    E = {k: np.zeros((len(rows), D), np.float16) for k in ("full", "crop", "open")}
    nwin = np.zeros(len(rows), np.int32)
    CH = 64
    with Pool(int(os.environ.get("NPROC", "40")), initializer=_init) as pool:
        it = pool.imap(windows, [(s, c) for _, _, c, s in rows], chunksize=8)
        buf = []
        for i, w in enumerate(it):
            buf.append((i, w))
            if len(buf) == CH or i == len(rows) - 1:
                ok = [(j, a) for j, a in buf if a is not None]
                if ok:
                    f, c, o = encode(model, [a for _, a in ok], dev)
                    for k, (j, a) in enumerate(ok):
                        E["full"][j], E["crop"][j], E["open"][j] = f[k], c[k], o[k]
                        nwin[j] = len(a)
                buf = []
                if (i + 1) % (CH * 50) == 0 or i == len(rows) - 1:
                    print(f"  {i + 1:,}/{len(rows):,}  {time.time() - t0:.0f} 秒", flush=True)
    hd = np.array([int(HD.search(s).group(1)) if HD.search(s) else 0 for _, _, _, s in rows], np.int8)
    np.savez_compressed(out, owner=np.array([r[0] for r in rows]), kind=np.array([r[1] for r in rows]),
                        color=np.array([str(r[2]).upper()[:1] for r in rows]), hd=hd, nwin=nwin, **E)
    print(f"完成 → {out}；解析失敗 {(nwin == 0).sum()} 盤；{time.time() - t0:.0f} 秒", flush=True)


if __name__ == "__main__":
    main()
