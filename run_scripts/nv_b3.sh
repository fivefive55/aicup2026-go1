cd ~/ff/aicup_player
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader
nohup sh -c 'CUDA_VISIBLE_DEVICES=1 NPROC=24 venv/bin/python kata_dump2.py out/kata2_trainbg3.npz data/train_bg3.csv > logs/kata2_bg3.log 2>&1; echo done > logs/kata2_bg3.done' > /dev/null 2>&1 < /dev/null &
echo started