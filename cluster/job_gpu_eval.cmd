#!/bin/bash
# Accuracy on the AMI test set (16 meetings) with the diarizer on one V100 and ASR on CPU cores,
# 4 meetings at a time.   qsub cluster/job_gpu_eval.cmd   (from ~/scratch/lcf)
#PBS -N lcf_gpu_eval
#PBS -o lcf_gpu_eval.log
#PBS -e lcf_gpu_eval.err
#PBS -l walltime=08:00:00
#PBS -l select=1:ncpus=16:ngpus=1:mem=64gb
#PBS -q gpuq
set -euo pipefail
ROOT="$HOME/scratch"
REPO="$ROOT/lcf/Live-Captions-Free"
ENV="$ROOT/lcf_env_gpu"
DATA="$ROOT/lcf_data"
OUT="$ROOT/lcf_runs/gpu_eval"
PARALLEL="${PARALLEL:-4}"
MEETINGS="${MEETINGS:-IS1009a+IS1009b+IS1009c+IS1009d+ES2004a+ES2004b+ES2004c+ES2004d+TS3003a+TS3003b+TS3003c+TS3003d+EN2002a+EN2002b+EN2002c+EN2002d}"
mkdir -p "$OUT"

# --- environment (offline; built once from wheels fetched on the login node) -------------
if [[ ! -x "$ENV/bin/python" ]]; then
  "$HOME/miniforge3/envs/venv_gpu/bin/python" -m venv "$ENV"
  "$ENV/bin/python" -m pip install -q --no-index --find-links "$ROOT/lcf_wheels" --find-links "$ROOT/lcf_wheels_gpu" \
    "numpy==1.26.4" "sherpa-onnx==2.0.3" "pydantic>=2.7" "rich>=13" coloredlogs flatbuffers packaging protobuf sympy pytest
  "$ENV/bin/python" -m pip install -q --no-index --no-deps --find-links "$ROOT/lcf_wheels_gpu" \
    "onnxruntime-gpu==1.16.3" nvidia-cuda-runtime-cu11 nvidia-cublas-cu11 nvidia-cufft-cu11 \
    nvidia-curand-cu11 nvidia-cudnn-cu11 nvidia-cuda-nvrtc-cu11
  "$ENV/bin/python" -m pip install -q --no-index --no-build-isolation --no-deps -e "$REPO"
  ln -sf "$ROOT/lcf_tools/ffmpeg" "$ENV/bin/ffmpeg"
fi
SITE="$ENV/lib/python3.11/site-packages/nvidia"
export LD_LIBRARY_PATH="$SITE/cuda_runtime/lib:$SITE/cublas/lib:$SITE/cufft/lib:$SITE/curand/lib:$SITE/cudnn/lib:$SITE/cuda_nvrtc/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$ENV/bin:$PATH"
export LCF_CONFIG="$REPO/cluster/cluster_gpu.toml"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # as in the team's job scripts

# --- pick the GPU with the most free memory (same idea as train_job_4gpu_rl.cmd) ----------
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]] && command -v nvidia-smi >/dev/null; then
  export CUDA_VISIBLE_DEVICES="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' | sort -t, -k2 -nr | head -1 | cut -d, -f1)"
fi
echo "[lcf] $(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader || true

# --- preflight: the diarizer must really run on CUDA -------------------------------------
cd "$REPO"
python - <<'PY'
import numpy as np, onnxruntime as ort, time
from lcf.config import load_settings
from lcf.diar.sortformer import build_from_settings
s = load_settings()
d = build_from_settings(s)
assert d.provider_in_use == "CUDAExecutionProvider", f"diarizer not on GPU: {d.provider_in_use}"
x = np.random.randn(16000 * 20).astype(np.float32) * 0.05
t = time.time(); [d.feed(x[i:i + 320]) for i in range(0, len(x), 320)]
print(f"[lcf] preflight OK: ORT {ort.__version__} {d.provider_in_use}, numpy {np.__version__}, "
      f"20 s audio in {time.time() - t:.1f} s, step p50 {np.median(d.step_ms):.0f} ms")
PY
python -m pytest -q -p no:cacheprovider tests 2>&1 | tail -3

# --- evaluate ------------------------------------------------------------------------------
run_one() {
  m="$1"
  [[ -s "$OUT/$m.score.json" ]] && { echo "$m already done"; return 0; }
  t0=$(date +%s)
  lcf-engine --file "$DATA/$m.wav" --speed 0 --plain --log "$OUT/$m.jsonl" > "$OUT/$m.txt" 2> "$OUT/$m.err" || { echo "$m FAILED"; tail -5 "$OUT/$m.err"; return 0; }
  lcf-bench score --log "$OUT/$m.jsonl" --rttm "$DATA/$m.rttm" > "$OUT/$m.score.json"
  python -c "import json;d=json.load(open('$OUT/$m.score.json'));a=d['attribution'];print('$m', d['words'], 'words', round(a['accuracy']*100,1), '% in', $(date +%s)-$t0, 's')"
}
export -f run_one; export OUT DATA
echo "${MEETINGS//+/ }" | tr ' ' '\n' | xargs -P "$PARALLEL" -I{} bash -c 'run_one {}'
python cluster/aggregate.py "$OUT"
