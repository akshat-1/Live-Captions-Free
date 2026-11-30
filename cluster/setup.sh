#!/bin/bash
# Offline setup inside a CPU job (run cluster/fetch_login.sh on the login node first).
set -euo pipefail
ROOT="$HOME/scratch"
ENV="$ROOT/lcf_env"
REPO="$ROOT/lcf/Live-Captions-Free"
export LCF_CONFIG="$REPO/cluster/cluster.toml"
# a plain venv on top of venv_gpu's Python 3.11 interpreter (venv_gpu itself is not modified)
[[ -x "$ENV/bin/python" ]] || "$HOME/miniforge3/envs/venv_gpu/bin/python" -m venv "$ENV"
PY="$ENV/bin/python"
"$PY" -m pip install -q --no-index --find-links "$ROOT/lcf_wheels" \
  "numpy==1.26.4" "onnxruntime==1.16.3" "sherpa-onnx==2.0.3" "pydantic>=2.7" "rich>=13" "soundfile>=0.12" pytest
"$PY" -m pip install -q --no-index --no-build-isolation --no-deps -e "$REPO"
ln -sf "$ROOT/lcf_tools/ffmpeg" "$ENV/bin/ffmpeg"
export PATH="$ENV/bin:$PATH"
cd "$REPO"
ffmpeg -version | head -1
python -m pytest -q
python cluster/speed_check.py "$ROOT/lcf_data/ES2004a.wav"
