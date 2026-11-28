cd ~/ff/aicup_player
if [ $(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c GPU-xxxxxxxx) -eq 0 ]; then
nohup sh -c 'CUDA_VISIBLE_DEVICES=1 venv/bin/python train_mvpool.py train --data out/k3_bg2.npz out/k3_bg3.npz out/k3_bg4.npz out/k3_bg1.npz --out models/mvpool_d.pt --steps 6000 --n 64 --m 8 --eval-every 500 > logs/mv_d.log 2>&1' > /dev/null 2>&1 < /dev/null &
echo started_d
else echo GPU1_BUSY; fi