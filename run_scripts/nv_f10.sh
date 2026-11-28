# 11/18：F10 = 模型 F 的訓練法（每批 256 人×4 盤、一半批次同段位難負例、AAM 1.0）用 D10 的資料（bg1–8）。
# 等 nv_bg8.sh 抽完（log 出現「開始訓練 D10」）後在 GPU 1 跟 D10 同時訓練 → out/mvF10_{v3,test2}.npz → ALLDONE
# 用法（在 ~/ff/aicup_player）：sh nv_f10.sh
cd ~/ff/aicup_player
R=$(ls data/train_bg*.csv | tr '\n' ' ')
(
  while ! grep -q -F 開始訓練 logs/nv_d10.log; do
    if grep -q -F 失敗 logs/nv_d10.log; then echo 抽特徵失敗，不跑 F10; exit 1; fi
    sleep 120
  done
  echo $(date) 開始訓練 F10
  CUDA_VISIBLE_DEVICES=1 venv/bin/python train_mvpool.py train --data out/k3_bg2.npz out/k3_bg3.npz out/k3_bg4.npz out/k3_bg1.npz out/k3_bg5.npz out/k3_bg6a.npz out/k3_bg6b.npz out/k3_bg7a.npz out/k3_bg7b.npz out/k3_bg8a.npz out/k3_bg8b.npz out/k3_bg8c.npz out/k3_bg8d.npz \
    --out models/mvpool_f10.pt --steps 10000 --n 256 --m 4 --hard-frac 0.5 --rank-csv $R --aam 1.0 --eval-every 500 --val-players data/val_players_D.txt > logs/mv_f10.log 2>&1 || { echo 訓練失敗; exit 1; }
  for s in v3 test2; do CUDA_VISIBLE_DEVICES=1 venv/bin/python train_mvpool.py embed --model models/mvpool_f10.pt --data out/k3_$s.npz --out out/mvF10_$s.npz || exit 1; done
  echo $(date) ALLDONE
) > logs/nv_f10.log 2>&1 < /dev/null &
sleep 3; cat logs/nv_f10.log; echo R=$R; grep -c -F val-players train_mvpool.py
