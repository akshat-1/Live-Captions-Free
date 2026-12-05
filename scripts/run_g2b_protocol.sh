#!/bin/bash
# Milestone G2b measurement protocol (sequential; AC power; 2 min cooldown before each gate run).
# Order fixed in the plan: single-change variants shuffled, baseline and `all` early and late.
# Usage: scripts/run_g2b_protocol.sh [first-step-number]   (resume from a step)
set -u
cd "$(dirname "$0")/.."
PY=.venv-lcf/bin/python
START=${1:-1}
step=0
run() {                                   # run <args...>: one protocol step, logged, never aborts the rest
  step=$((step + 1))
  [ "$step" -lt "$START" ] && return 0
  echo "=== step $step: $* ($(date '+%F %T'))"
  "$@"
  echo "=== step $step exit $? ($(date '+%F %T'))"
}
G="$PY scripts/gate_g2b.py"
run $G --variant baseline   --run baseline-1
run $G --variant adaptive   --run adaptive
run $G --variant pin-nospin --run pin-nospin
run $G --variant vad-gate   --run vad-gate
run $G --variant all        --run all-1
run $G --variant pin-spin   --run pin-spin
run $G --variant pin-other  --run pin-other
run $G --variant all        --run chunk-12 --set diar.chunk_len=12
run $G --variant baseline   --run baseline-2
run $G --variant all        --run all-2threads --diar-threads 2
run $G --variant all        --run all-2
run $G --variant baseline   --run pauses-ungated --clip pauses --no-silence
run $G --variant all        --run pauses-gated --clip pauses --no-silence --ref-run pauses-ungated
run $G --summary
# diarizer-only experiments (speed + frame accuracy on ES2004a), 60 s cooldown each
D="scripts/diar_only_g2b.py"
OV=scratch/venv-ov/bin/python
run bash -c "sleep 60; $PY $D --provider cpu --run cpu-4t"
run bash -c "sleep 60; $PY $D --provider cpu --chunk-len 12 --run cpu-4t-chunk12"
run bash -c "sleep 60; $OV $D --provider cpu --run ov-venv-cpu-ep"
run bash -c "sleep 60; $OV $D --provider openvino:CPU --run ov-cpu"
run bash -c "sleep 60; $OV $D --provider openvino:GPU --run ov-igpu"
A="$PY scripts/ami_g2b.py"
run $A --variant baseline --set-name subset --meetings IS1009a IS1009c ES2004b TS3003a
run $A --variant all      --set-name subset --meetings IS1009a IS1009c ES2004b TS3003a
run $A --compare subset
if $PY -c "import json,sys; sys.exit(0 if json.load(open('reports/g2b/ami-subset.json'))['clean'] else 1)"; then
  run $A --variant all --set-name full --meetings ALL
else
  step=$((step + 1)); echo "=== step $step: subset NOT clean: full 16 not run (stop rule)"
fi
run $A --variant all --gate4a
echo "=== protocol done $(date '+%F %T')"
