#!/bin/bash
# One-time setup on the cluster (run inside a CPU job). Everything lives in ~/scratch (home quota is full).
set -euo pipefail
ROOT="$HOME/scratch"
ENV="$ROOT/lcf_env"
REPO="$ROOT/lcf/Live-Captions-Free"
DATA="$ROOT/lcf_data"
export LCF_CONFIG="$REPO/cluster/cluster.toml"
CONDA="$HOME/miniforge3/bin/conda"

if [[ ! -x "$ENV/bin/python" ]]; then
  "$CONDA" create -y -p "$ENV" -c conda-forge python=3.11 "numpy=1.26" ffmpeg libsndfile
fi
PY="$ENV/bin/python"
# onnxruntime 1.16.3 = last CPU wheel built for glibc 2.17; sherpa-onnx bundles its own runtime
"$PY" -m pip install -q "onnxruntime==1.16.3" "sherpa-onnx==2.0.3" "pydantic>=2.7" "rich>=13" "soundfile>=0.12" pytest
"$PY" -m pip install -q --no-deps -e "$REPO"

"$ENV/bin/lcf-models" fetch --cpu-only

mkdir -p "$DATA"
for m in IS1009a IS1009b IS1009c IS1009d ES2004a ES2004b ES2004c ES2004d TS3003a TS3003b TS3003c TS3003d EN2002a EN2002b EN2002c EN2002d; do
  [[ -s "$DATA/$m.wav" ]] || curl -sfL -o "$DATA/$m.wav" "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/$m/audio/$m.Mix-Headset.wav"
  [[ -s "$DATA/$m.rttm" ]] || curl -sfL -o "$DATA/$m.rttm" "https://raw.githubusercontent.com/pyannote/AMI-diarization-setup/main/only_words/rttms/test/$m.rttm"
done
ls -la "$DATA" | head -40
md5sum "$DATA"/ES2004a.* 

cd "$REPO"
PATH="$ENV/bin:$PATH" "$PY" -m pytest -q
"$PY" cluster/speed_check.py "$DATA/ES2004a.wav"
