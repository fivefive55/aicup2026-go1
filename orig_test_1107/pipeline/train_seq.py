"""訓練連續片段神經網路（seq_model.py），損失 GE2E。設定事先定好，見 PLAN_序列模型.md。

    python pipeline/train_seq.py --features player-features --index player_index_nohd.json --ckpt-dir seq/model

每一步：隨機 N 位玩家 × 每人 M 盤，每盤隨機取連續 L 手（不足補零）。
  N = 40（McIlroy-Young 2021）；M = 10（Wan 2018 的設定；論文的 M = 20 在 16 GB 顯卡放不下 40×20×32 個窗口）
優化器：SGD、動量 0.9、學習率 0.01、每 4 萬步減半（McIlroy-Young 2021）；
  GE2E 的 w、b 初始 (10, −5)，梯度縮放 0.01；梯度範數上限 3（Wan 2018）。
固定步數，最後一步的模型就是要用的模型（final.pth），不拿驗證集挑。

監看（不拿來挑模型，只用來確認有在學）：從訓練玩家裡固定拿出 --monitor-players 位（≥20 盤）不參與訓練，
  每 --monitor-every 步：前 10 盤當參考，後 10 盤當題目，算 1 盤、5 盤一題時第一名猜對的比例。
當機或關掉後，加 --resume 從 last.pt 接著跑（每 --save-every 步存一次）。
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
import torch
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, os.path.dirname(__file__))
from seq_model import GE2E, GameEncoder  # noqa: E402

BAD = (OSError, EOFError, ValueError, zlib.error)


def load_game(feat_dir, key):
    with gzip.open(os.path.join(feat_dir, key + ".npy.gz"), "rb") as f:
        arr = np.load(f)
    if arr.ndim != 4 or len(arr) == 0:
        raise ValueError(f"{key} 形狀不對 {arr.shape}")
    return arr


def crop(arr, L, rng, from_start=False):
    """連續 L 手（隨機起點，或 from_start 時一律從第一手開始）；回傳 (L,17,19,19) uint8、位置 (L,)、有效 (L,)。"""
    n = len(arr)
    s = 0 if from_start else int(rng.integers(0, max(1, n - L + 1)))
    seg = arr[s:s + L]
    out = np.zeros((L,) + arr.shape[1:], np.uint8)
    out[:len(seg)] = seg
    pos = np.arange(s, s + L, dtype=np.int64)
    mask = np.zeros(L, bool)
    mask[:len(seg)] = True
    return out, pos, mask


class BatchStream(IterableDataset):
    """每個 worker 自己組完整的 batch（N 位 × M 盤）；種子綁 worker 與「第幾輪」，續跑時不會重抽同一批。"""

    def __init__(self, index, feat_dir, n, m, L, seed, from_start=False):
        self.players = [p for p, ks in index.items() if len(ks) >= m]
        self.index, self.feat_dir, self.n, self.m, self.L, self.seed = index, feat_dir, n, m, L, seed
        self.from_start = from_start
        self.round = 0

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        rng = np.random.default_rng([self.seed, self.round, wid])
        bad = 0
        while True:
            players = rng.choice(len(self.players), self.n, replace=False)
            W, P, K = [], [], []
            for pi in players:
                keys = self.index[self.players[pi]]
                order = rng.permutation(len(keys))
                got = 0
                for j in order:
                    try:
                        arr = load_game(self.feat_dir, keys[j])
                    except BAD as e:
                        bad += 1
                        if bad <= 5 or bad % 1000 == 0:
                            print(f"  [worker {wid}] 跳過讀不出來的特徵檔（累計 {bad}）：{type(e).__name__}: {e}", flush=True)
                        continue
                    w, p, k = crop(arr, self.L, rng, self.from_start)
                    W.append(w); P.append(p); K.append(k)
                    got += 1
                    if got == self.m:
                        break
                if got < self.m:   # 這位玩家能讀的局不夠，整批丟掉重抽
                    break
            else:
                yield torch.from_numpy(np.stack(W)), torch.from_numpy(np.stack(P)), torch.from_numpy(np.stack(K))


def embed_games(model, games, device, L_max=512, chunk=32):
    """整盤推論（跟正式推論同一套）：games 是 list of (n,17,19,19) uint8。"""
    outs = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(games), chunk):
            part = [g[:L_max] for g in games[i:i + chunk]]
            L = max(len(g) for g in part)
            W = np.zeros((len(part), L) + part[0].shape[1:], np.uint8)
            M = np.zeros((len(part), L), bool)
            for j, g in enumerate(part):
                W[j, :len(g)] = g
                M[j, :len(g)] = True
            pos = torch.arange(L).expand(len(part), L)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                e = model(torch.from_numpy(W).to(device), pos.to(device), torch.from_numpy(M).to(device))
            outs.append(e.float().cpu().numpy())
    return np.concatenate(outs)


def monitor(model, mon, device):
    """mon：{player: [20 個 game array]}。回傳 (1 盤一題, 5 盤一題) 第一名猜對的比例。"""
    names = list(mon)
    E = {p: embed_games(model, mon[p], device) for p in names}
    C = np.stack([E[p][:10].mean(0) for p in names])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    acc1, acc5 = [], []
    for i, p in enumerate(names):
        q = E[p][10:]
        acc1 += list((q @ C.T).argmax(1) == i)
        for s in (0, 5):
            v = q[s:s + 5].mean(0)
            acc5.append((C @ v).argmax() == i)
    model.train()
    return float(np.mean(acc1)), float(np.mean(acc5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="player-features")
    ap.add_argument("--index", required=True)
    ap.add_argument("--exclude-players", help="這些玩家一律不參與訓練（例如 local_val\\holdout_players.txt）")
    ap.add_argument("--ckpt-dir", default="seq/model")
    ap.add_argument("--steps", type=int, default=30_000)
    ap.add_argument("--n-players", type=int, default=40)
    ap.add_argument("--m-games", type=int, default=10)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--halve-every", type=int, default=40_000)
    ap.add_argument("--clip", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--log-interval", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--monitor-every", type=int, default=2000)
    ap.add_argument("--monitor-players", type=int, default=200)
    ap.add_argument("--give-up-step", type=int, default=6000,
                    help="到這一步監看 5 盤還不到亂猜的 3 倍就停（0 = 不停）")
    ap.add_argument("--no-checkpoint", action="store_true", help="不重算（記憶體夠大時較快）")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"torch {torch.__version__} | device {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    with open(args.index, encoding="utf-8") as f:
        index = json.load(f)
    if args.exclude_players:
        with open(args.exclude_players, encoding="utf-8") as f:
            ex = {line.strip() for line in f if line.strip()}
        before = len(index)
        index = {p: ks for p, ks in index.items() if p not in ex}
        print(f"排除指定玩家：{before - len(index)} 位", flush=True)

    # 監看玩家：固定種子挑出 ≥20 盤的玩家，不參與訓練
    rng = np.random.default_rng(args.seed)
    rich = sorted(p for p, ks in index.items() if len(ks) >= 20)
    mon_names = list(rng.choice(rich, min(args.monitor_players, len(rich) // 2), replace=False))
    train_index = {p: ks for p, ks in index.items() if p not in set(mon_names)}
    usable = sum(len(ks) >= args.m_games for ks in train_index.values())
    print(f"訓練玩家 {len(train_index):,}（≥{args.m_games} 盤可抽的 {usable:,}）、"
          f"{sum(map(len, train_index.values())):,} 局；監看玩家 {len(mon_names)}", flush=True)
    if usable < args.n_players:
        sys.exit(f"可抽的玩家只有 {usable} 位，少於每批要的 {args.n_players} 位")

    mon = {}
    for p in mon_names:
        ks = sorted(index[p])
        games = []
        for k in rng.permutation(ks):
            try:
                games.append(load_game(args.features, k))
            except BAD:
                continue
            if len(games) == 20:
                break
        if len(games) == 20:
            mon[p] = games
    print(f"監看資料載入完成：{len(mon)} 位 × 20 盤", flush=True)

    model = GameEncoder().to(device)
    crit = GE2E().to(device)
    opt = torch.optim.SGD([{"params": model.parameters(), "scale": 1.0},
                           {"params": crit.parameters(), "scale": 0.01}], lr=args.lr, momentum=0.9)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    with open(os.path.join(args.ckpt_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args) | {"torch": torch.__version__, "monitor_players": mon_names}, f, indent=2)
    print(f"參數量：{sum(p.numel() for p in model.parameters()):,}", flush=True)

    last = os.path.join(args.ckpt_dir, "last.pt")
    step, history, resumes = 0, [], 0
    if args.resume and os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); crit.load_state_dict(ck["crit"]); opt.load_state_dict(ck["opt"])
        step, history, resumes = ck["step"], ck["history"], ck.get("resumes", 0) + 1
        print(f"從 last.pt 續跑：第 {step:,} 步（第 {resumes} 次續跑）", flush=True)

    def save_last():
        torch.save({"model": model.state_dict(), "crit": crit.state_dict(), "opt": opt.state_dict(),
                    "step": step, "history": history, "resumes": resumes}, last + ".tmp")
        os.replace(last + ".tmp", last)

    if step == 0:
        a1, a5 = monitor(model, mon, device)
        print(f"  未訓練：監看 1 盤 {a1:.3f} / 5 盤 {a5:.3f}（亂猜 {1 / max(1, len(mon)):.3f}）", flush=True)

    ds = BatchStream(train_index, args.features, args.n_players, args.m_games, args.seq_len, args.seed)
    model.train()
    t0, run_loss, run_acc, run_n, restarts, start_step = time.time(), 0.0, 0.0, 0, 0, step
    while step < args.steps:
        ds.round = 1000 * resumes + restarts
        loader = DataLoader(ds, batch_size=None, num_workers=args.workers, pin_memory=device.type == "cuda",
                            persistent_workers=False, prefetch_factor=2 if args.workers else None)
        try:
            for W, P, K in loader:
                W, P, K = W.to(device, non_blocking=True), P.to(device), K.to(device)
                lr = args.lr * 0.5 ** (step // args.halve_every)
                for g in opt.param_groups:
                    g["lr"] = lr * g["scale"]
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    e = model(W, P, K, checkpoint=not args.no_checkpoint)
                loss, acc = crit(e.float().view(args.n_players, args.m_games, -1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(crit.parameters()), args.clip)
                opt.step()
                step += 1
                run_loss += loss.item() / (args.n_players * args.m_games); run_acc += acc.item(); run_n += 1
                if step % args.log_interval == 0:
                    done_here = step - start_step
                    eta = (time.time() - t0) / max(1, done_here) * (args.steps - step) / 3600
                    mem = f"  顯卡記憶體峰值 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB" if device.type == "cuda" else ""
                    print(f"  step {step:,}/{args.steps:,}  loss {run_loss / run_n:.4f}  批內猜對 {run_acc / run_n:.3f}  "
                          f"w {crit.w.item():.2f}  lr {lr:.1e}  {(time.time() - t0) / 60:.1f} 分  預估還要 {eta:.1f} 小時{mem}",
                          flush=True)
                    history.append({"step": step, "loss": run_loss / run_n, "batch_acc": run_acc / run_n,
                                    "minutes": (time.time() - t0) / 60})
                    run_loss, run_acc, run_n = 0.0, 0.0, 0
                if step % args.monitor_every == 0 or step == args.steps:
                    a1, a5 = monitor(model, mon, device)
                    history.append({"step": step, "monitor_1game": a1, "monitor_5games": a5})
                    print(f"  [監看] step {step:,}：1 盤 {a1:.3f} / 5 盤 {a5:.3f}（亂猜 {1 / len(mon):.3f}）", flush=True)
                    # 事先定好的停損：到 --give-up-step 步，5 盤一題還不到亂猜的 3 倍，就是沒在學（向量塌成一點），
                    # 不要浪費一整晚，直接停下來回報
                    if args.give_up_step and step >= args.give_up_step and a5 < 3 / len(mon):
                        save_last()
                        pd.DataFrame(history).to_csv(os.path.join(args.ckpt_dir, "history.csv"), index=False)
                        print(f"[停損] 第 {step:,} 步監看 5 盤只有 {a5:.3f}（亂猜的 3 倍是 {3 / len(mon):.3f}），模型沒在學，"
                              "停止訓練。詳見 logs 裡最新的 seq_*.txt。", flush=True)
                        sys.exit(3)
                if step % args.save_every == 0 or step == args.steps:
                    save_last()
                    pd.DataFrame(history).to_csv(os.path.join(args.ckpt_dir, "history.csv"), index=False)
                if step >= args.steps:
                    break
        except RuntimeError as e:
            if "DataLoader worker" not in str(e) and "exited unexpectedly" not in str(e):
                raise
            restarts += 1
            print(f"  [警告] DataLoader worker 意外結束，重建後從 step {step:,} 繼續（第 {restarts} 次）", flush=True)
            if restarts > 50:
                raise
        finally:
            del loader

    torch.save(model.state_dict(), os.path.join(args.ckpt_dir, "final.pth"))
    print(f"訓練完成：{step:,} 步，存 final.pth", flush=True)


if __name__ == "__main__":
    main()
