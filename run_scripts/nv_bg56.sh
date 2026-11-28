cd ~/ff/aicup_player
for g in 0 1; do
  u=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $g)
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q $u; then echo "GPU $g busy"; exit 1; fi
done
nohup sh -c 'CUDA_VISIBLE_DEVICES=1 NPROC=16 venv/bin/python kata_dump3.py out/k3_bg5.npz data/train_bg5.csv > logs/k3_bg5.log 2>&1; CUDA_VISIBLE_DEVICES=1 NPROC=16 venv/bin/python kata_dump3.py out/k3_bg6b.npz data/train_bg6b.csv > logs/k3_bg6b.log 2>&1; echo done > logs/k3_bg56_gpu1.done' > /dev/null 2>&1 < /dev/null &
nohup sh -c 'CUDA_VISIBLE_DEVICES=0 NPROC=16 venv/bin/python kata_dump3.py out/k3_bg6a.npz data/train_bg6a.csv > logs/k3_bg6a.log 2>&1; echo done > logs/k3_bg56_gpu0.done' > /dev/null 2>&1 < /dev/null &
sleep 90
tail -n 2 logs/k3_bg5.log logs/k3_bg6a.log
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
