cd ~/ff/aicup_player
pkill -u $USER -f 'mvpool_[a].pt'
sleep 5
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader
if [ $(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c GPU-xxxxxxxx) -eq 0 ]; then
nohup sh -c 'CUDA_VISIBLE_DEVICES=1 NPROC=24 venv/bin/python kata_dump3.py out/k3_bg4.npz data/train_bg4.csv > logs/k3_bg4.log 2>&1; CUDA_VISIBLE_DEVICES=1 NPROC=24 venv/bin/python kata_dump3.py out/k3_bg1.npz data/train_bg.csv > logs/k3_bg1.log 2>&1; echo done > logs/k3_gpu1b.done' > /dev/null 2>&1 < /dev/null &
echo started_gpu1
fi
tail -n 2 logs/mv_b.log