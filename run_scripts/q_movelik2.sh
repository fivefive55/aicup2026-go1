# 方向 A 大版本（A2）：12 層、192 通道、64 維個人碼，其他同 A。排隊程式在 ~/ff/go1/movelik2 執行。
while ! grep -qF "ENV OK" ../env.log; do sleep 20; done
[ -f movelik.py ] || ../venv/bin/python -c "import zipfile; zipfile.ZipFile('../go1_pack1_movelik.zip').extractall('.')"
cp ../movelik.py movelik.py
export KIT_NPROC=16
[ -f work/meta.json ] || ../venv/bin/python movelik.py prep --data data --work work --per-game 24 --nval 200 > prep.log 2>&1 || exit 1
[ -f work/final.pt ] || ../venv/bin/python movelik.py train --work work --hours 6 --ch 192 --blocks 12 --kdim 64 > train.log 2>&1 || exit 1
../venv/bin/python movelik.py score --work work --out results > score.log 2>&1 || exit 1
echo ALLDONE > done.flag
