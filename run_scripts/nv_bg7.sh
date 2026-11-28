# 11/17 晚：抽 bg7（每人再補最多 16 盤）→ 訓練一般版 D9（bg1–7、12000 步）→ 抽 v3／test2 向量 out/mvD9_{v3,test2}.npz
# 帳號最多 2 張卡：GPU 0 是賽道二 E9、GPU 1 是 D8 → 全部排在 GPU 1，等 D8 ALLDONE 後依序做。
# 用法（在 ~/ff/aicup_player）：sh nv_bg7.sh
cd ~/ff/aicup_player
u1=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i 1)
nohup sh -c "while ! grep -q ALLDONE logs/nv_d8.log; do sleep 120; done; \
 while nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q $u1; do sleep 120; done; \
 for s in a b; do CUDA_VISIBLE_DEVICES=1 NPROC=16 venv/bin/python kata_dump3.py out/k3_bg7\$s.npz data/train_bg7\$s.csv > logs/k3_bg7\$s.log 2>&1 || { echo 抽 bg7\$s 失敗; exit 1; }; done; \
 echo \$(date) 開始訓練 D9; \
 CUDA_VISIBLE_DEVICES=1 venv/bin/python train_mvpool.py train --data out/k3_bg2.npz out/k3_bg3.npz out/k3_bg4.npz out/k3_bg1.npz out/k3_bg5.npz out/k3_bg6a.npz out/k3_bg6b.npz out/k3_bg7a.npz out/k3_bg7b.npz \
   --out models/mvpool_d9.pt --steps 12000 --n 64 --m 8 --eval-every 500 --val-players data/val_players_D.txt > logs/mv_d9.log 2>&1 || { echo 訓練失敗; exit 1; }; \
 for s in v3 test2; do CUDA_VISIBLE_DEVICES=1 venv/bin/python train_mvpool.py embed --model models/mvpool_d9.pt --data out/k3_\$s.npz --out out/mvD9_\$s.npz || exit 1; done; \
 echo \$(date) ALLDONE" > logs/nv_d9.log 2>&1 < /dev/null &
sleep 5; cat logs/nv_d9.log; ps -u $USER -o pid,args | grep -F nv_d8.log | grep -v grep
