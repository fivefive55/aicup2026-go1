# 11/20 對手側：v3、正式題每盤「對手那一色」的 KataGo 特徵 → F10 向量；訓練玩家自己那一色的 F10 向量（當對手的代表向量）。
# 排隊程式在 ~/ff/go1/opp 執行（X05）。可續跑：每一步做過就跳過。
[ -f chk_v3.npz ] || ../venv/bin/python train_mvpool_h.py embed --model mvpool_f10.pt --data ../k3/k3_v3.npz --out chk_v3.npz >> embed.log 2>&1 || exit 1  # 對帳：要跟 NV15 的 mvF10_v3 一樣
[ -f csv/done ] || ../venv/bin/python opp_csv.py ../movelik/data csv > csv.log 2>&1 || exit 1
[ -f ../k3/k3o_v3.npz ] || (cd ../kata && NPROC=30 BATCH=256 ../venv/bin/python kata_dump3.py ../k3/k3o_v3.npz ../opp/csv/v3_cand.csv ../opp/csv/v3_q.csv) >> extract.log 2>&1 || exit 1
[ -f ../k3/k3o_test2.npz ] || (cd ../kata && NPROC=30 BATCH=256 ../venv/bin/python kata_dump3.py ../k3/k3o_test2.npz ../opp/csv/pub_cand.csv ../opp/csv/pub_q.csv ../opp/csv/priv_cand.csv ../opp/csv/priv_q.csv) >> extract.log 2>&1 || exit 1
for s in v3 test2; do
  [ -f mvF10opp_$s.npz ] || ../venv/bin/python train_mvpool_h.py embed --model mvpool_f10.pt --data ../k3/k3o_$s.npz --out mvF10opp_$s.npz >> embed.log 2>&1 || exit 1
done
for b in 1 2 3 4 5 6a 6b 7a 7b 8a 8b 8c 8d; do
  [ -f emb_bg$b.npz ] || ../venv/bin/python train_mvpool_h.py embed --model mvpool_f10.pt --data ../k3/k3_bg$b.npz --out emb_bg$b.npz >> embed.log 2>&1 || exit 1
done
echo ALLDONE > done.flag
