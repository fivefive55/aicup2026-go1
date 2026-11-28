"""第 2 步：Triplet Loss 訓練（官方 notebook 第 2、3 節改寫，超參數預設值與 baseline 相同）。

    python pipeline/train_player.py --features player-features --index player_index.json

DataLoader 的多 worker 在 Windows 也能用（Dataset 定義在模組層級，不依賴 fork）。
每個 epoch 存一份 checkpoint，另存 loss 最低的 best_model.pth，並寫 history.csv。
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
import zlib

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, os.path.dirname(__file__))
from network import GoPlayerResNet  # noqa: E402


def load_window(feat_dir, key, rng):
    """載入一局的全部窗口，隨機回傳其中一手。"""
    with gzip.open(os.path.join(feat_dir, key + ".npy.gz"), "rb") as f:
        arr = np.load(f)
    return arr[rng.integers(len(arr))]


class TripletDataset(IterableDataset):
    """挑兩位玩家 → 正例挑兩局 → 各取一手。種子同時綁 worker 與 epoch，避免重複取樣。"""

    def __init__(self, index, feat_dir, steps_per_epoch, batch_size, seed):
        self.players = list(index.keys())
        self.index = index
        self.feat_dir = feat_dir
        self.samples = steps_per_epoch * batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        nworkers = info.num_workers if info else 1
        rng = np.random.default_rng(self.seed + 1000 * self.epoch + wid)
        self.epoch += 1

        bad = 0
        for _ in range(self.samples // nworkers):
            pos_player, neg_player = rng.choice(self.players, 2, replace=False)
            a_key, p_key = rng.choice(self.index[pos_player], 2, replace=False)
            neg_games = self.index[neg_player]
            n_key = neg_games[rng.integers(len(neg_games))]
            try:
                yield (load_window(self.feat_dir, a_key, rng),
                       load_window(self.feat_dir, p_key, rng),
                       load_window(self.feat_dir, n_key, rng))
            except (OSError, EOFError, ValueError, zlib.error) as e:
                # 缺檔或壞檔（例如當機時寫壞的）就跳過；用 tools/verify_features.py 找出並重抽
                bad += 1
                if bad <= 5 or bad % 1000 == 0:
                    print(f"  [worker {wid}] 跳過讀不出來的特徵檔（累計 {bad}）：{type(e).__name__}: {e}",
                          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="player-features")
    ap.add_argument("--index", default="player_index.json")
    ap.add_argument("--ckpt-dir", default="player-trained-models")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--steps-per-epoch", type=int, default=15_000)
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=0, help="學習率從 0 線性升到 --lr 的步數")
    ap.add_argument("--schedule", choices=["constant", "cosine"], default="constant",
                    help="cosine：warmup 之後依餘弦降到 --lr 的 1%%（以 --epochs 的總步數計）")
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--log-interval", type=int, default=1000)
    ap.add_argument("--save-every", type=int, default=2000, help="每幾步存一次可續跑的 last.pt")
    ap.add_argument("--resume", action="store_true", help="ckpt-dir 裡有 last.pt 就從那裡接著訓練")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"torch {torch.__version__} | device {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    with open(args.index, encoding="utf-8") as f:
        index = json.load(f)
    print(f"索引：{len(index):,} 位玩家 / {sum(len(v) for v in index.values()):,} 局")
    if len(index) < 2:
        sys.exit(f"{args.index} 裡的玩家少於 2 位，沒辦法組 triplet")

    dataset = TripletDataset(index, args.features, args.steps_per_epoch, args.batch_size, args.seed)

    def make_loader(seed_offset):
        # 重建 loader 時換一組種子，避免重抽到跟剛才一樣的 triplet
        dataset.epoch = seed_offset
        return DataLoader(dataset, batch_size=args.batch_size, num_workers=args.workers,
                          pin_memory=device.type == "cuda", persistent_workers=args.workers > 0,
                          drop_last=True)

    model = GoPlayerResNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = torch.nn.TripletMarginLoss(margin=args.margin, p=2, reduction="mean")
    os.makedirs(args.ckpt_dir, exist_ok=True)
    with open(os.path.join(args.ckpt_dir, "train_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args) | {"torch": torch.__version__}, f, indent=2)

    last_path = os.path.join(args.ckpt_dir, "last.pt")
    history, best, start_epoch, start_steps, start_loss, resumes = [], float("inf"), 0, 0, 0.0, 0
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        history, best = ck["history"], ck["best"]
        start_epoch, start_steps, start_loss = ck["epoch"], ck["steps"], ck["run_loss"]
        resumes = ck.get("resumes", 0) + 1
        print(f"從 last.pt 續跑：epoch {start_epoch + 1}、step {start_steps:,}", flush=True)

    def save_last(epoch, steps, run_loss):
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
                    "best": best, "epoch": epoch, "steps": steps, "run_loss": run_loss, "resumes": resumes},
                   last_path + ".tmp")
        os.replace(last_path + ".tmp", last_path)

    total_steps = args.epochs * args.steps_per_epoch

    def lr_at(step):
        """依全域步數算學習率；每步直接設定，所以續跑時不需要另存 scheduler。預設（constant、無 warmup）同 baseline。"""
        if step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        if args.schedule == "cosine":
            prog = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
            return args.lr * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * prog)))
        return args.lr

    model.train()
    restarts = 0
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        steps, run_loss = (start_steps, start_loss) if epoch == start_epoch else (0, 0.0)
        rounds = 0
        while steps < args.steps_per_epoch:
            loader = make_loader(1000 * epoch + 100 * resumes + rounds)
            rounds += 1
            got = 0
            try:
                for anchor, positive, negative in loader:
                    got += 1
                    n = anchor.size(0)
                    x = torch.cat([anchor, positive, negative], 0).to(device, non_blocking=True)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        a, p, neg = model(x.float()).split(n)
                        loss = criterion(a, p, neg)
                    lr = lr_at(epoch * args.steps_per_epoch + steps)
                    for group in optimizer.param_groups:
                        group["lr"] = lr
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    run_loss += loss.item()
                    steps += 1
                    if steps % args.log_interval == 0:
                        print(f"  ep{epoch + 1} step {steps:,}  loss {run_loss / steps:.4f}  lr {lr:.1e}  "
                              f"{(time.time() - t0) / 60:.1f} 分", flush=True)
                    if steps % args.save_every == 0:
                        save_last(epoch, steps, run_loss)
                    if steps >= args.steps_per_epoch:
                        break
            except RuntimeError as e:
                # DataLoader 的 worker 被系統殺掉或當掉時，PyTorch 會丟 RuntimeError；重建 loader 接著跑
                if "DataLoader worker" not in str(e) and "exited unexpectedly" not in str(e):
                    raise
                restarts += 1
                print(f"  [警告] DataLoader worker 意外結束，重建後從 step {steps:,} 繼續（第 {restarts} 次）",
                      flush=True)
                if restarts > 20:
                    raise
                continue
            finally:
                del loader
            if got == 0:
                sys.exit("DataLoader 一筆資料都沒產生，請用 tools/verify_features.py 檢查特徵檔")

        avg = run_loss / max(steps, 1)
        minutes = (time.time() - t0) / 60
        history.append({"epoch": epoch + 1, "loss": avg, "steps": steps, "minutes": minutes})
        print(f"Epoch {epoch + 1}/{args.epochs}  loss {avg:.4f}  {minutes:.1f} 分", flush=True)
        torch.save(model.state_dict(), os.path.join(args.ckpt_dir, f"epoch_{epoch + 1}.pth"))
        if avg < best:
            best = avg
            torch.save(model.state_dict(), os.path.join(args.ckpt_dir, "best_model.pth"))
            print(f"  新的最低 loss {best:.4f}，已存 best_model.pth")
        pd.DataFrame(history).to_csv(os.path.join(args.ckpt_dir, "history.csv"), index=False)
        save_last(epoch + 1, 0, 0.0)

    print(f"訓練完成，最低 loss {best:.4f}。初始 loss 約等於 margin ({args.margin})；"
          "第一個 epoch 結束還貼在 margin 代表沒學到東西。")


if __name__ == "__main__":
    main()
