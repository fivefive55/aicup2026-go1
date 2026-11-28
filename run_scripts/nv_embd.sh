cd ~/ff/aicup_player
grep "??" logs/mv_d.log | tail -1
CUDA_VISIBLE_DEVICES=1 venv/bin/python train_mvpool.py embed --model models/mvpool_d.pt --data out/k3_v3.npz --out out/mvD_v3.npz 2>&1 | tail -1
CUDA_VISIBLE_DEVICES=1 venv/bin/python train_mvpool.py embed --model models/mvpool_d.pt --data out/k3_test2.npz --out out/mvD_test2.npz 2>&1 | tail -1