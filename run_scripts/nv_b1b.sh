cd ~/ff/aicup_player
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
nohup sh -c 'CUDA_VISIBLE_DEVICES=2 NPROC=20 venv/bin/python kata_dump2.py out/kata2_trainbg1b.npz data/train_bg1b.csv > logs/kata2_bg1b.log 2>&1; echo done > logs/kata2_bg1b.done' > /dev/null 2>&1 < /dev/null &
echo started; tail -n 1 logs/kata2_bg4.log