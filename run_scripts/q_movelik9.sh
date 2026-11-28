# 方向 A：A5 的大網路（14 層、256 通道、64 維個人碼）＋每盤 64 手（A5 是 24 手，訓練局面約 2.7 倍），訓練 11 小時。
# 排隊程式在 ~/ff/go1/movelik9 執行（X05）。可續跑：前處理做過就跳過、train 從 work/last.pt 接著跑。計分用 BN 修正版。
while ! grep -qF "ENV OK" ../env.log; do sleep 20; done
[ -d data ] || cp -r ../movelik/data data
[ -f kit.py ] || ../venv/bin/python -c "import zipfile; zipfile.ZipFile('../go1_pack1_movelik.zip').extractall('.')"
cp ../movelik.py movelik.py
grep -q was_training movelik.py || exit 1
export KIT_NPROC=16
[ -f work/meta.json ] || ../venv/bin/python movelik.py prep --data data --work work --per-game 64 --nval 200 > prep.log 2>&1 || exit 1
[ -f work/final.pt ] || ../venv/bin/python movelik.py train --work work --hours 11 --ch 256 --blocks 14 --kdim 64 > train.log 2>&1 || exit 1
../venv/bin/python movelik.py score --work work --out results > score.log 2>&1 || exit 1
echo ALLDONE > done.flag
