#!/bin/bash
# Accuracy run: replays meetings as fast as possible through the full CPU pipeline and scores them.
# qsub -q small20 -v MEETINGS=IS1009a+IS1009b cluster/job_eval.cmd     (qsub -v values can't contain commas)
#PBS -N lcf_eval
#PBS -o lcf_eval.log
#PBS -e lcf_eval.err
#PBS -l walltime=12:00:00
#PBS -l select=1:ncpus=8:mem=24gb
set -euo pipefail
ROOT="$HOME/scratch"
ENV="$ROOT/lcf_env"
REPO="$ROOT/lcf/Live-Captions-Free"
DATA="$ROOT/lcf_data"
OUT="$ROOT/lcf_runs/eval"
export LCF_CONFIG="$REPO/cluster/cluster.toml"
export PATH="$ENV/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT"
cd "$REPO"
for m in ${MEETINGS//+/ }; do
  echo "=== $m $(date)"
  lcf-engine --file "$DATA/$m.wav" --speed 0 --plain --log "$OUT/$m.jsonl" > "$OUT/$m.txt" 2> "$OUT/$m.err"
  lcf-bench score --log "$OUT/$m.jsonl" --rttm "$DATA/$m.rttm" > "$OUT/$m.score.json"
  python -c "import json;d=json.load(open('$OUT/$m.score.json'));a=d['attribution'];print('$m', d['words'], 'words', round(a['accuracy']*100,1), '%', a['mapping'])"
done
