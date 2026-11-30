#!/bin/bash
# Gate 2 latency on an all-CPU node: real-time (1x) replay of a 5-min AMI excerpt + silence/music clip.
# Numbers describe the CPU configuration, not the laptop GPU one.
#PBS -N lcf_rt
#PBS -o lcf_rt.log
#PBS -e lcf_rt.err
#PBS -l walltime=03:00:00
#PBS -l select=1:ncpus=16:mem=32gb
set -euo pipefail
ROOT="$HOME/scratch"; ENV="$ROOT/lcf_env"; DATA="$ROOT/lcf_data"
REPO="${REPO:-$ROOT/lcf/Live-Captions-Free}"
export PYTHONPATH="$REPO"   # a separate code copy can run without touching the shared checkout
export LCF_CONFIG="$REPO/cluster/${RT_CONFIG:-cluster_rt.toml}"
export PATH="$ENV/bin:$PATH"
cd "$REPO"
echo "[lcf] $(hostname) $(nproc) cpus, $(grep -m1 'model name' /proc/cpuinfo)"
lcf-bench asr-diar --clip "$DATA/${RT_MEETING:-ES2004a}.wav" --rttm "$DATA/${RT_MEETING:-ES2004a}.rttm" \
  --start "${RT_START:-240}" --duration "${RT_DURATION:-300}" \
  --silence "$DATA/silence_music.wav" --out "$ROOT/lcf_runs/rt${RT_TAG:-}" || true
