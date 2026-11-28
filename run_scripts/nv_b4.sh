cd ~/ff/aicup_player
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
nohup sh -c 'CUDA_VISIBLE_DEVICES=1 NPROC=24 venv/bin/python kata_dump2.py out/kata2_trainbg4.npz data/train_bg4.csv > logs/kata2_bg4.log 2>&1; echo done > logs/kata2_bg4.done' > /dev/null 2>&1 < /dev/null &
echo started