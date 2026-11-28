cd ~/ff/aicup_player
ps -o pid,user,etime,cmd -p 3576860 | cut -c1-120
nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c GPU-xxxxxxxx
nohup sh -c 'CUDA_VISIBLE_DEVICES=1 NPROC=20 venv/bin/python kata_dump2.py out/kata2_trainbg1b.npz data/train_bg1b.csv > logs/kata2_bg1b.log 2>&1; echo done > logs/kata2_bg1b.done' > /dev/null 2>&1 < /dev/null &
sleep 45; tail -n 1 logs/kata2_bg1b.log