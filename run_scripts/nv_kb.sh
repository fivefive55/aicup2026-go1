cd ~/ff/aicup_player
nohup sh -c 'CUDA_VISIBLE_DEVICES=2 NPROC=24 venv/bin/python kata_dump.py out/kata_trainbg.npz data/train_bg.csv > logs/kata_bg.log 2>&1; echo done > logs/kata_bg.done' > /dev/null 2>&1 < /dev/null &
sleep 60; tail -n 2 logs/kata_bg.log