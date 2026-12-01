#!/bin/bash
#PBS -N lcf_dprof
#PBS -o lcf_dprof.log
#PBS -e lcf_dprof.err
#PBS -l walltime=08:00:00
#PBS -l select=1:ncpus=8:mem=16gb
set -euo pipefail
ROOT="$HOME/scratch"; ENV="$ROOT/lcf_env"; DATA="$ROOT/lcf_data"
REPO="${REPO:-$ROOT/lcf/Live-Captions-Free}"
export PYTHONPATH="$REPO" LCF_CONFIG="$REPO/cluster/cluster.toml" PATH="$ENV/bin:$PATH"
cd "$REPO"
MEETINGS="${MEETINGS:-IS1009a+ES2004a}"
# MEETINGS: "+"-separated (qsub -v values cannot contain commas)
python cluster/diar_profiles.py ${MEETINGS//+/ }
