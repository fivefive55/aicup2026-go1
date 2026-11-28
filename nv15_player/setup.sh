set -e
cd ~/ff/aicup_player
mkdir -p models logs
if [ ! -x venv/bin/python ]; then
  python3 -m venv venv
  venv/bin/pip install -q --upgrade pip
  venv/bin/pip install -q torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
  venv/bin/pip install -q numpy pandas
fi
venv/bin/python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())'
echo setup done $(date)