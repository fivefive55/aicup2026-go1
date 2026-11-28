# 方向 A：A12 = 從 movelik10 已訓練好的模型接著再練 18 小時（同一份前處理資料、同網路，學習率 0.0005 重新做 cosine（11/21 第十一輪三家都說 1e-3 太熱））。
# 理由：A7、A10 的內部驗證到訓練結束都還在上升，瓶頸是訓練時間。可續跑：train 有 work/last.pt 就接著跑。
while ! grep -qF "ENV OK" ../env.log; do sleep 20; done
[ -f ../movelik10/work/final.pt ] || exit 1
mkdir -p work
for f in train.npz val.npz v3.npz pub2.npz priv2.npz meta.json; do [ -f work/$f ] || cp -l ../movelik10/work/$f work/$f; done
[ -f kit.py ] || ../venv/bin/python -c "import zipfile; zipfile.ZipFile('../go1_pack1_movelik.zip').extractall('.')"
cp ../movelik.py movelik.py
grep -q was_training movelik.py || exit 1
grep -q -- '--init' movelik.py || exit 1
export KIT_NPROC=16
[ -f work/final.pt ] || ../venv/bin/python movelik.py train --work work --init ../movelik10/work/final.pt --lr 0.0005 --hours 18 --ch 192 --blocks 12 --kdim 64 > train.log 2>&1 || exit 1
../venv/bin/python movelik.py score --work work --out results > score.log 2>&1 || exit 1
echo ALLDONE > done.flag