# 11/19 方向 A：個人化落子模型，在 實驗室工作站（RTX 5080）跑。前處理 → 訓練 6 小時 → 計分。
# 輸出 ~/ff/go1/movelik/results/movelik_{v3,pub2,priv2}.npz；log ~/ff/go1/movelik/{prep,train,score}.log；總 log run.log
# 用法：cd ~/ff/go1 && sh x05_movelik.sh
cd ~/ff/go1
while ! grep -qF "ENV OK" env.log; do sleep 20; done
mkdir -p movelik && cd movelik
[ -f movelik.py ] || venv_unzip=1
../venv/bin/python -c "import zipfile; zipfile.ZipFile('../go1_pack1_movelik.zip').extractall('.')"
cp ../movelik.py movelik.py
export KIT_NPROC=16
(
  echo $(date) 前處理
  [ -f work/meta.json ] || ../venv/bin/python movelik.py prep --data data --work work --per-game 24 --nval 200 > prep.log 2>&1 || { echo 前處理失敗; exit 1; }
  echo $(date) 訓練
  [ -f work/final.pt ] || ../venv/bin/python movelik.py train --work work --hours 6 > train.log 2>&1 || { echo 訓練失敗; exit 1; }
  echo $(date) 計分
  ../venv/bin/python movelik.py score --work work --out results > score.log 2>&1 || { echo 計分失敗; exit 1; }
  echo $(date) ALLDONE
) > run.log 2>&1 < /dev/null &
sleep 2; cat run.log
