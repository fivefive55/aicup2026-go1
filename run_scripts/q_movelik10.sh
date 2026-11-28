# 方向 A：A2 設定（12 層、192 通道、64 維個人碼），每盤取 128 手（A7 是 64 手），訓練 10 小時。
# 排隊程式在 ~/ff/go1/movelik10 執行（X06）。可續跑：前處理做過就跳過、train 從 work/last.pt 接著跑。
while ! grep -qF "ENV OK" ../env.log; do sleep 20; done
[ -d data ] || cp -r ../movelik/data data
[ -f movelik.py ] || ../venv/bin/python -c "import zipfile; zipfile.ZipFile('../go1_pack1_movelik.zip').extractall('.')"
cp ../movelik.py movelik.py
export KIT_NPROC=16
[ -f work/meta.json ] || ../venv/bin/python movelik.py prep --data data --work work --per-game 128 --nval 200 > prep.log 2>&1 || exit 1
[ -f work/final.pt ] || ../venv/bin/python movelik.py train --work work --hours 10 --ch 192 --blocks 12 --kdim 64 > train.log 2>&1 || exit 1
../venv/bin/python movelik.py score --work work --out results > score.log 2>&1 || exit 1
echo ALLDONE > done.flag
