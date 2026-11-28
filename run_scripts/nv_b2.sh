cd ~/ff/aicup_player
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader
nohup sh -c 'CUDA_VISIBLE_DEVICES=1 NPROC=20 venv/bin/python kata_dump2.py out/kata2_trainbg2.npz data/train_bg2.csv > logs/kata2_bg2.log 2>&1; echo done > logs/kata2_bg2.done' > /dev/null 2>&1 < /dev/null &
sleep 30; tail -n 1 logs/kata2_bg2.log