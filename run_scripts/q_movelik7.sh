# 方向 A：A2 設定（12 層、192 通道、64 維個人碼），每盤取 64 手（A2 是 24 手）→ 訓練局面約 2.7 倍，訓練 9 小時。
# 排隊程式在 ~/ff/go1/movelik7 執行（X06）。可續跑：前處理做過就跳過、train 從 work/last.pt 接著跑。
while ! grep -qF "ENV OK" ../env.log; do sleep 20; done
[ -d data ] || cp -r ../movelik2/data data
[ -f movelik.py ] || ../venv/bin/python -c "import zipfile; zipfile.ZipFile('../go1_pack1_movelik.zip').extractall('.')"
cp ../movelik.py movelik.py
export KIT_NPROC=16
[ -f work/meta.json ] || ../venv/bin/python movelik.py prep --data data --work work --per-game 64 --nval 200 > prep.log 2>&1 || exit 1
[ -f work/final.pt ] || ../venv/bin/python movelik.py train --work work --hours 9 --ch 192 --blocks 12 --kdim 64 > train.log 2>&1 || exit 1
../venv/bin/python movelik.py score --work work --out results > score.log 2>&1 || exit 1
echo ALLDONE > done.flag
