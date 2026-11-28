cd ~/ff/aicup_player
nohup sh -c 'while [ ! -f logs/kata_bg.done ]; do sleep 30; done; CUDA_VISIBLE_DEVICES=2 NPROC=24 venv/bin/python kata_dump2.py out/kata2_v3.npz data/v3/player_identification_candidates_val.csv data/v3/player_identification_test_val.csv > logs/kata2_v3.log 2>&1; echo done > logs/kata2_v3.done' > /dev/null 2>&1 < /dev/null &
echo queued; tail -n 1 logs/kata_bg.log