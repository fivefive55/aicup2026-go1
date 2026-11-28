cd ~/ff/aicup_player
[ -f train_mvpool_1116.py ] || cp train_mvpool.py train_mvpool_1116.py
mv train_mvpool_new.py train_mvpool.py
nohup sh -c '
venv/bin/python train_mvpool.py train --data out/k3_bg2.npz out/k3_bg3.npz out/k3_bg4.npz out/k3_bg1.npz --out x --dump-val data/val_players_D.txt
venv/bin/python mvpos.py out/k3_bg1.npz data/train_bg.csv
venv/bin/python mvpos.py out/k3_bg2.npz data/train_bg2.csv
venv/bin/python mvpos.py out/k3_bg3.npz data/train_bg3.csv
venv/bin/python mvpos.py out/k3_bg4.npz data/train_bg4.csv
venv/bin/python mvpos.py out/k3_v3.npz data/v3/player_identification_candidates_val.csv data/v3/player_identification_test_val.csv
venv/bin/python mvpos.py out/k3_test2.npz data/test2/player_identification_candidates2_public.csv data/test2/player_identification_test2_public.csv data/test2/player_identification_candidates2_private.csv data/test2/player_identification_test2_private.csv
echo ALLDONE' > logs/mvpos.log 2>&1 < /dev/null &
sleep 60; cat logs/mvpos.log
