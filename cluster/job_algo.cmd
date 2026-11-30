#!/bin/bash
#PBS -N lcf_algo
#PBS -o lcf_algo.log
#PBS -e lcf_algo.err
#PBS -l walltime=01:00:00
#PBS -l select=1:ncpus=8:mem=16gb
set -euo pipefail
ROOT="$HOME/scratch"; ENV="$ROOT/lcf_env"; REPO="$ROOT/lcf/Live-Captions-Free"; DATA="$ROOT/lcf_data"
export LCF_CONFIG="$REPO/cluster/cluster.toml" PATH="$ENV/bin:$PATH"
cd "$REPO"
python cluster/algo_latency.py "$DATA/ES2004a.wav" "$DATA/ES2004a.rttm" 240 300
