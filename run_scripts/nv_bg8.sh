# 11/18：D10。抽 bg8（每人再補最多 64 盤，共 158,512 盤，分 a–d 四份）：GPU 0 抽 a、b，GPU 1 抽 c、d（同時）
# → 訓練一般版 D10（bg1–8、15000 步，GPU 0）→ 抽 v3／test2 向量 out/mvD10_{v3,test2}.npz → ALLDONE
# 用法（在 ~/ff/aicup_player）：sh nv_bg8.sh
cd ~/ff/aicup_player
dump() { g=$1; shift; for s in "$@"; do CUDA_VISIBLE_DEVICES=$g NPROC=16 venv/bin/python kata_dump3.py out/k3_bg8$s.npz data/train_bg8$s.csv > logs/k3_bg8$s.log 2>&1 || { echo 抽 bg8$s 失敗; return 1; }; done; }
(
  echo $(date) 開始抽 bg8
  dump 0 a b & p0=$!
  dump 1 c d & p1=$!
  wait $p0 || { echo GPU0 抽失敗; exit 1; }
  wait $p1 || { echo GPU1 抽失敗; exit 1; }
  echo $(date) 開始訓練 D10
  CUDA_VISIBLE_DEVICES=0 venv/bin/python train_mvpool.py train --data out/k3_bg2.npz out/k3_bg3.npz out/k3_bg4.npz out/k3_bg1.npz out/k3_bg5.npz out/k3_bg6a.npz out/k3_bg6b.npz out/k3_bg7a.npz out/k3_bg7b.npz out/k3_bg8a.npz out/k3_bg8b.npz out/k3_bg8c.npz out/k3_bg8d.npz \
    --out models/mvpool_d10.pt --steps 15000 --n 64 --m 8 --eval-every 500 --val-players data/val_players_D.txt > logs/mv_d10.log 2>&1 || { echo 訓練失敗; exit 1; }
  for s in v3 test2; do CUDA_VISIBLE_DEVICES=0 venv/bin/python train_mvpool.py embed --model models/mvpool_d10.pt --data out/k3_$s.npz --out out/mvD10_$s.npz || exit 1; done
  echo $(date) ALLDONE
) > logs/nv_d10.log 2>&1 < /dev/null &
sleep 20; cat logs/nv_d10.log; ps -u $USER -o pid,args | grep -F kata_dump3 | grep -v -F grep | wc -l
