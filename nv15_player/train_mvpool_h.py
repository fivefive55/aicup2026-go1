"""KataGo 逐手特徵 → 可學習的池化（11/15）。取代「整盤平均」：每一手的 [resid; played]（768 維）→ 小 Transformer
→ 注意力統計池化（Snyder et al., ICASSP 2018；Okabe et al., Interspeech 2018）→ 256 維、L2 正規化；
損失 GE2E（Wan et al., ICASSP 2018；McIlroy-Young et al., NeurIPS 2021 用同樣的損失做西洋棋玩家辨識）。
  訓練：python train_mvpool.py train --data out/k3_bg2.npz [...] --out models/mvpool.pt
  抽向量：python train_mvpool.py embed --model models/mvpool.pt --data out/k3_v3.npz --out out/mvemb_v3.npz
"""
# 11/19 H 版（train_mvpool_h.py）：從 g10 版複製，加 --d（寬度）、--ckpt（每層 activation checkpoint 省記憶體）。
# 只改模型大小，其他跟 F10 一樣；net_from_state 從權重推回 d。
import argparse
import math
import time

from torch.utils.checkpoint import checkpoint

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

L_MAX = 192
CKPT = False
USE_SC = False   # 11/19 G10：每手另加 4 個純量（mv_logp／mv_rank／mv_ent／mv_top，kata_dump3 有存但以前沒用）


def scalars(z):
    """4 個逐手純量，縮放到約 0–3：logp 截到 [-12, 0]／4、log1p(rank)／2、entropy／2、top。"""
    return np.stack([np.clip(z["mv_logp"].astype(np.float32), -12, 0) / 4, np.log1p(z["mv_rank"].astype(np.float32)) / 2,
                     z["mv_ent"].astype(np.float32) / 2, z["mv_top"].astype(np.float32)], 1).astype(np.float16)


def load(path):
    import os
    z = np.load(path)
    stem = path[:-4]
    res = np.load(stem + "_mvres.npy", mmap_mode="r")
    ply = np.load(stem + "_mvply.npy", mmap_mode="r")
    # 11/17：每手落點（0–360，mvpos.py 從 SGF 補算）；沒有這個檔時是 None，--use-pos 會報錯
    mp = np.load(stem + "_mvpos.npy", mmap_mode="r") if os.path.exists(stem + "_mvpos.npy") else None
    if mp is not None and (len(mp) != len(res) or mp.min() < 0 or mp.max() > 360):
        raise SystemExit(f"{stem}_mvpos.npy 長度或數值不對")
    g = z["mv_game"]
    G = len(z["owner"])
    start = np.searchsorted(g, np.arange(G), "left")
    end = np.searchsorted(g, np.arange(G), "right")
    return dict(owner=z["owner"], kind=z["kind"], color=z["color"], res=res, ply=ply, no=z["mv_no"], col=z["mv_col"],
                mpos=mp, start=start, end=end, sc=scalars(z) if USE_SC else None)


def game_tensor(d, gi, crop=None, rng=None):
    """回傳 (x, no, col, pos)：col 是這手的執色（0 黑 1 白），pos 是落點（沒有落點檔時全 0）。"""
    s, e = d["start"][gi], d["end"][gi]
    if crop and e - s > crop:
        s = s + int(rng.integers(0, e - s - crop + 1))
        e = s + crop
    e = min(e, s + L_MAX)
    parts = [d["res"][s:e], d["ply"][s:e]] + ([d["sc"][s:e]] if d.get("sc") is not None else [])
    x = np.concatenate(parts, 1).astype(np.float32)
    no = np.minimum(d["no"][s:e] // 4, 99).astype(np.int64)
    col = np.asarray(d["col"][s:e], np.int64).clip(0, 1)
    pos = np.asarray(d["mpos"][s:e], np.int64).clip(0, 360) if d["mpos"] is not None else np.zeros(e - s, np.int64)
    return x, no, col, pos


class Net(nn.Module):
    def __init__(self, din=768, d=256, layers=2, heads=4, out=256, drop=0.1, use_col=False, use_pos=False):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(din), nn.Linear(din, d))
        self.pos = nn.Embedding(100, d)
        # 11/17：執色輸入、落點位置輸入（D 會用到「習慣下在哪個角」，直接給它）
        self.colemb = nn.Embedding(2, d) if use_col else None
        self.posemb = nn.Embedding(361, d) if use_pos else None
        for m in (self.colemb, self.posemb):
            if m is not None:
                nn.init.normal_(m.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, "gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, out))

    def forward(self, x, no, mask, col=None, pos=None):
        h = self.inp(x) + self.pos(no)
        if self.colemb is not None:
            h = h + self.colemb(col)
        if self.posemb is not None:
            h = h + self.posemb(pos)
        if CKPT and self.training:
            for lyr in self.enc.layers:
                h = checkpoint(lyr, h, None, ~mask, use_reentrant=False)
        else:
            h = self.enc(h, src_key_padding_mask=~mask)
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(a, 1).unsqueeze(-1)
        mu = (w * h).sum(1)
        sd = ((w * (h - mu.unsqueeze(1)) ** 2).sum(1) + 1e-5).sqrt()
        return F.normalize(self.head(torch.cat([mu, sd], 1)), dim=-1)


def batchify(items, dev):
    """items：game_tensor 的 (x, no, col, pos)。回傳 (X, N, M, C, P)，Net 用 net(X, N, M, C, P)。"""
    L = max(len(it[0]) for it in items)
    X = np.zeros((len(items), L, items[0][0].shape[1]), np.float32)
    N = np.zeros((len(items), L), np.int64)
    M = np.zeros((len(items), L), bool)
    C = np.zeros((len(items), L), np.int64)
    P = np.zeros((len(items), L), np.int64)
    for i, (x, no, col, pos) in enumerate(items):
        k = len(x)
        X[i, :k], N[i, :k], M[i, :k], C[i, :k], P[i, :k] = x, no, True, col, pos
    return tuple(torch.from_numpy(a).to(dev) for a in (X, N, M, C, P))


class GE2E(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(10.0))
        self.b = nn.Parameter(torch.tensor(-5.0))

    def forward(self, e, gcol=None):
        """gcol：(N, M) 每盤的執色。給了就用「跨執色正樣本」：每盤跟同一位玩家另一種執色的盤的中心比
        （那位玩家這批沒有另一色時，退回其他盤的中心）。實測：同色盤 cosine 比異色高 0.09。"""
        N, M, _ = e.shape
        cent = F.normalize(e.mean(1), dim=-1)
        excl = F.normalize((e.sum(1, keepdim=True) - e) / (M - 1), dim=-1)
        if gcol is not None:
            opp = (gcol[:, :, None] != gcol[:, None, :]).float()
            cnt = opp.sum(-1, keepdim=True)
            xo = F.normalize(torch.einsum("nij,njd->nid", opp, e) / cnt.clamp(min=1), dim=-1)
            excl = torch.where(cnt > 0, xo, excl)
        cos = torch.einsum("nmd,kd->nmk", e, cent).clone()
        idx = torch.arange(N, device=e.device)
        cos[idx, :, idx] = (e * excl).sum(-1)
        S = self.w.clamp(min=1e-6) * cos + self.b
        tgt = idx[:, None].expand(N, M).reshape(-1)
        return F.cross_entropy(S.reshape(N * M, N), tgt), (S.argmax(-1).reshape(-1) == tgt).float().mean()


class AAM(nn.Module):
    """AAM-softmax（ArcFace；Deng et al., CVPR 2019）：對全部訓練玩家分類的輔助損失。"""
    def __init__(self, n_cls, d=256, m=0.2, s=30.0):
        super().__init__()
        self.W = nn.Parameter(torch.randn(n_cls, d) * 0.01)
        self.m, self.s = m, s

    def forward(self, e, y):
        cos = e @ F.normalize(self.W, dim=-1).T
        th = torch.acos(cos.gather(1, y[:, None]).clamp(-1 + 1e-6, 1 - 1e-6))
        logit = cos.scatter(1, y[:, None], torch.cos(th + self.m))
        return F.cross_entropy(self.s * logit, y)


def load_ranks(paths):
    rk = {}
    for p in paths:
        import pandas as pd
        t = pd.read_csv(p, usecols=["player_id", "rank"], dtype=str).drop_duplicates("player_id")
        rk.update(dict(zip(t.player_id, t["rank"])))
    return rk


@torch.no_grad()
def embed_all(net, d, games, dev, bs=128):
    net.eval()
    out = []
    for i in range(0, len(games), bs):
        out.append(net(*batchify([game_tensor(d, g) for g in games[i:i + bs]], dev)).cpu().numpy())
    net.train()
    return np.concatenate(out)


def val_score(net, d, vplayers, by, dev, rng):
    """驗證玩家：前 10 盤當候選、其餘每盤當一題（1 盤題），算第一名命中率與官方分數。"""
    games, owners = [], []
    for p in vplayers:
        games += list(by[p])
        owners += [p] * len(by[p])
    E = embed_all(net, d, games, dev)
    owners = np.array(owners)
    C, Q, qo = [], [], []
    for j, p in enumerate(vplayers):
        ii = np.where(owners == p)[0]
        nc = min(10, len(ii) // 2)
        C.append(E[ii[:nc]].mean(0))
        for k in ii[nc:]:
            Q.append(E[k])
            qo.append(j)
    C = F.normalize(torch.tensor(np.stack(C)), dim=-1).numpy()
    S = np.stack(Q) @ C.T
    qo = np.array(qo)
    r = (S > S[np.arange(len(S)), qo][:, None]).sum(1)
    return (r == 0).mean(), np.where(r < 5, np.exp(-r), 0).mean()


def split(args, ds, rng):
    by = {}
    for di, d in enumerate(ds):
        for gi, o in enumerate(d["owner"]):
            if d["end"][gi] > d["start"][gi]:
                by.setdefault(str(o), []).append((di, gi))
    if args.val_players:
        # 11/17：固定驗證玩家（= D 當時的驗證玩家，分數才能跟 D 比）。他們所有的盤都不拿來訓練；
        # 驗證只用他們在第一個資料檔裡的盤（跟 D 當時一樣）。
        vset = set(open(args.val_players).read().split())
        vpl = sorted(p for p in vset if any(di == 0 for di, _ in by.get(p, [])))
        players = sorted(p for p, g in by.items() if len(g) >= args.min_games and p not in vset)
        rng.shuffle(players)
        tpl = players
        vby = {p: [gi for di, gi in by[p] if di == 0] for p in vpl}
    else:
        players = sorted(p for p, g in by.items() if len(g) >= args.min_games)
        rng.shuffle(players)
        nv = int(len(players) * args.val_frac)
        vpl, tpl = players[:nv], players[nv:]
        # 驗證只支援第一個資料檔（簡化）：把驗證玩家限制在 ds[0]
        vpl = [p for p in vpl if all(di == 0 for di, _ in by[p])]
        vby = {p: [gi for _, gi in by[p]] for p in vpl}
    return by, vpl, tpl, vby


def train(args):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    ds = [load(p) for p in args.data]
    if args.use_pos and any(d["mpos"] is None for d in ds):
        raise SystemExit("--use-pos 需要每個資料檔都有 _mvpos.npy（先跑 mvpos.py）")
    by, vpl, tpl, vby = split(args, ds, rng)
    if args.dump_val:
        open(args.dump_val, "w").write("\n".join(vpl))
        print(f"驗證玩家 {len(vpl)} 人 → {args.dump_val}", flush=True)
        return
    # 11/16 深度／廣度對照：只動訓練玩家（驗證玩家保持原樣，分數才可比）
    if args.player_frac < 1:
        tpl = tpl[:int(len(tpl) * args.player_frac)]
    if args.max_games:
        r2 = np.random.default_rng(12345)
        for p in tpl:
            g = by[p]
            if len(g) > args.max_games:
                by[p] = [g[i] for i in sorted(r2.choice(len(g), args.max_games, replace=False))]
    print(f"訓練玩家 {len(tpl)}、驗證玩家 {len(vpl)}；裝置 {dev}", flush=True)
    # 同段位難負例（Hermans et al., 2017）：hard_frac 的批次只從同一個段位抽玩家（人數不足就不用）
    buckets = []
    if args.hard_frac > 0:
        rk = load_ranks(args.rank_csv)
        bk = {}
        for i, p in enumerate(tpl):
            bk.setdefault(rk.get(p, "?"), []).append(i)
        buckets = [np.array(v) for v in bk.values() if len(v) >= args.n]
        print(f"段位桶 {len(bk)} 個，可用（≥{args.n} 人）{len(buckets)} 個", flush=True)
    print(f"層數 {args.layers}、執色輸入 {args.use_col}、落點輸入 {args.use_pos}、跨執色正樣本 {args.cross}", flush=True)
    print(f"逐手純量輸入 {USE_SC}", flush=True)
    print(f"寬度 {args.d}、checkpoint {CKPT}", flush=True)
    net = Net(din=772 if USE_SC else 768, d=args.d, drop=args.dropout, layers=args.layers, use_col=args.use_col, use_pos=args.use_pos).to(dev)
    print(f"參數量 {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M", flush=True)
    crit = GE2E().to(dev)
    params = list(net.parameters()) + list(crit.parameters())
    aam = None
    if args.aam > 0:
        aam = AAM(len(tpl)).to(dev)
        params += list(aam.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    best, t0 = -1, time.time()
    for step in range(1, args.steps + 1):
        if buckets and rng.random() < args.hard_frac:
            b = buckets[int(rng.integers(len(buckets)))]
            ps = rng.choice(b, args.n, replace=False)
        else:
            ps = rng.choice(len(tpl), args.n, replace=False)
        items, gc = [], []
        for pi in ps:
            gs = by[tpl[pi]]
            pick = None
            if args.cross:   # 黑白各半（不夠就隨機）
                bl = [k for k, (di, gi) in enumerate(gs) if ds[di]["color"][gi] == "B"]
                wh = [k for k, (di, gi) in enumerate(gs) if ds[di]["color"][gi] != "B"]
                h = args.m // 2
                if len(bl) >= h and len(wh) >= args.m - h:
                    pick = list(rng.choice(bl, h, replace=False)) + list(rng.choice(wh, args.m - h, replace=False))
            if pick is None:
                pick = rng.choice(len(gs), args.m, replace=False)
            for k in pick:
                di, gi = gs[k]
                items.append(game_tensor(ds[di], gi, crop=args.crop, rng=rng))
                gc.append(0 if ds[di]["color"][gi] == "B" else 1)
        X, N, M, C, P = batchify(items, dev)
        e = net(X, N, M, C, P).view(args.n, args.m, -1)
        loss, acc = crit(e, torch.as_tensor(gc, device=dev).view(args.n, args.m) if args.cross else None)
        if aam is not None:
            y = torch.as_tensor(np.repeat(ps, args.m), device=dev)
            loss = loss + args.aam * aam(e.reshape(-1, e.shape[-1]), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            a1, sc = val_score(net, ds[0], vpl, vby, dev, rng)
            tag = ""
            if sc > best:
                best = sc
                torch.save(net.state_dict(), args.out)
                tag = "（存檔）"
            print(f"[{time.time() - t0:5.0f}s] 第 {step} 步 損失 {loss.item():.3f} 批內準確 {acc.item():.3f} | 驗證 1 盤題 top1 {a1:.3f} 官方 {sc:.4f} {tag}", flush=True)


def net_from_state(sd):
    """從權重推回模型設定（層數、有沒有執色／落點輸入），舊模型照樣能載入。"""
    layers = 1 + max(int(k.split(".")[2]) for k in sd if k.startswith("enc.layers."))
    return Net(din=sd["inp.0.weight"].shape[0], d=sd["inp.1.weight"].shape[0], layers=layers, use_col="colemb.weight" in sd, use_pos="posemb.weight" in sd)


def embed(args):
    global USE_SC
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sd = torch.load(args.model, map_location=dev)
    USE_SC = sd["inp.0.weight"].shape[0] == 772
    net = net_from_state(sd).to(dev)
    net.load_state_dict(sd)
    d = load(args.data)
    if net.posemb is not None and d["mpos"] is None:
        raise SystemExit("這個模型用到落點，但資料檔沒有 _mvpos.npy（先跑 mvpos.py）")
    games = list(range(len(d["owner"])))
    ok = np.array([d["end"][g] > d["start"][g] for g in games])
    E = np.zeros((len(games), 256), np.float32)
    E[ok] = embed_all(net, d, [g for g in games if ok[g]], dev)
    np.savez(args.out, owner=d["owner"], kind=d["kind"], color=d["color"], emb=E.astype(np.float16))
    print(f"完成 → {args.out}（{ok.sum()} 盤）", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "embed"])
    ap.add_argument("--data", nargs="+")
    ap.add_argument("--model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--crop", type=int, default=0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--min-games", type=int, default=12)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--hard-frac", type=float, default=0.0)
    ap.add_argument("--rank-csv", nargs="*", default=[])
    ap.add_argument("--aam", type=float, default=0.0)
    ap.add_argument("--max-games", type=int, default=0, help="每位訓練玩家最多用幾盤（0 = 全部）")
    ap.add_argument("--player-frac", type=float, default=1.0, help="只用前多少比例的訓練玩家")
    # 11/17 加資料重訓用
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--ckpt", action="store_true")
    ap.add_argument("--use-col", action="store_true", help="每手加執色輸入")
    ap.add_argument("--use-pos", action="store_true", help="每手加落點位置輸入（要 _mvpos.npy）")
    ap.add_argument("--cross", action="store_true", help="跨執色正樣本＋每人黑白各半")
    ap.add_argument("--val-players", default="", help="固定驗證玩家名單（例如 D 當時的驗證玩家）")
    ap.add_argument("--dump-val", default="", help="只把切出來的驗證玩家寫到這個檔就結束")
    ap.add_argument("--use-sc", action="store_true", help="11/19 G10：每手加 4 個純量（logp、rank、entropy、top）")
    a = ap.parse_args()
    USE_SC = a.use_sc
    CKPT = a.ckpt
    if a.mode == "embed":
        a.data = a.data[0]
        embed(a)
    else:
        train(a)
