cd ~/ff/aicup_player
venv/bin/python - <<'EOF'
import sys, json, torch
sys.path.insert(0,"ref"); import humansl as H
sd=torch.load("models/b18c384nbt-humanv0.ckpt",map_location="cpu",weights_only=False,pickle_module=H._RestrictedPickle)
json.dump(sd["config"],open("models/kata_cfg.json","w")); print("cfg ok")
EOF
head -21 data/v3/player_identification_candidates_val.csv > /tmp/ff_k20.csv
CUDA_VISIBLE_DEVICES=2 NPROC=4 timeout 900 venv/bin/python kata_dump.py /tmp/ff_k20.npz /tmp/ff_k20.csv 2>&1 | grep -v Warning | tail -4
venv/bin/python -c "import numpy as np; z=np.load('/tmp/ff_k20.npz'); print(z['cnt'].sum(1), z['mv_rank'][:20], float(z['mv_logp'].astype(float).mean()), np.isfinite(z['resid'].astype(float)).all())"
tail -2 logs/seq_*.log