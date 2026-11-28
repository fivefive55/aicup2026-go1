# 11/20：movelik.py 計分 bug 修正後（val_top1 會把模型切回訓練模式 → BatchNorm 用批次統計），用同一個 final.pt 重新計分 A2、A。
# 排隊程式在 ~/ff/go1 執行（X06）。結果寫 results_fix/，不動原本的 results/。做過就跳過。
while ! grep -qF "ENV OK" env.log; do sleep 20; done
for d in movelik2 movelikA_rs; do
  cd ~/ff/go1/$d || exit 1
  [ -f kit.py ] || ../venv/bin/python -c "import zipfile; zipfile.ZipFile('../go1_pack1_movelik.zip').extractall('.')"
  cp ../movelik.py movelik.py
  grep -q was_training movelik.py || exit 1
  [ -f results_fix/movelik_priv2.npz ] || ../venv/bin/python movelik.py score --work work --out results_fix > score_fix.log 2>&1 || exit 1
done
echo ALLDONE > ~/ff/go1/rescore.flag
