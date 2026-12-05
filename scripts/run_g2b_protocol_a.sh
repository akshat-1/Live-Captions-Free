#!/bin/bash
# G2b option A protocol (docs/manual/G2b-gate.md): pin-spin repeat, heat soak, battery, pause clip,
# experiments, AMI subset vs baseline, (full 16 if clean), Gate 4a.
# Usage: scripts/run_g2b_protocol_a.sh [first-step-number]
set -u
cd "$(dirname "$0")/.."
PY=.venv-lcf/bin/python
START=${1:-1}
step=0
run() {
  step=$((step + 1))
  [ "$step" -lt "$START" ] && return 0
  echo "=== step $step: $* ($(date '+%F %T'))"
  "$@"
  echo "=== step $step exit $? ($(date '+%F %T'))"
}
ac() { cat /sys/class/power_supply/ADP1/online 2>/dev/null; }
wait_for() {   # wait_for <0|1> <seconds>: wait until AC online == $1
  local want=$1 limit=$2 t=0
  while [ "$(ac)" != "$want" ] && [ "$t" -lt "$limit" ]; do sleep 5; t=$((t + 5)); done
  [ "$(ac)" == "$want" ]
}
G="$PY scripts/gate_g2b.py"

# battery test first (battery full now); skipped for later if not unplugged within 30 min
step=$((step + 1))
if [ "$step" -ge "$START" ]; then
  echo "=== step $step: battery test: waiting up to 30 min for the charger to be unplugged ($(date '+%F %T'))"
  if wait_for 0 1800; then
    $G --variant pin-spin   --run pin-spin-batt   --battery --min-start-pct 90
    echo "=== pin-spin-batt exit $?"
    $G --variant pin-nospin --run pin-nospin-batt --battery
    echo "=== pin-nospin-batt exit $?"
    echo "=== battery test done: plug the charger back in ($(date '+%F %T'))"
    wait_for 1 7200 || { echo "=== still on battery after 2 h: stopping"; exit 1; }
  else
    echo "=== not unplugged: battery test postponed (run: scripts/run_g2b_protocol_a.sh 1 later)"
  fi
  echo "=== step $step exit 0 ($(date '+%F %T'))"
fi

run $G --variant pin-spin --run pin-spin-2
run $G --variant pin-spin --run pin-spin-hot-1 --cooldown 0
run $G --variant pin-spin --run pin-spin-hot-2 --cooldown 0
run $G --variant pin-spin --run pin-spin-hot-3 --cooldown 0
run $G --variant pin-spin --run pauses-pinspin --clip pauses --no-silence
run $G --summary
D="scripts/diar_only_g2b.py"
OV=scratch/venv-ov/bin/python
run bash -c "sleep 60; $PY $D --provider cpu --run cpu-4t"
run bash -c "sleep 60; $PY $D --provider cpu --spinning on --run cpu-4t-spin"
run bash -c "sleep 60; $PY $D --provider cpu --chunk-len 12 --run cpu-4t-chunk12"
run bash -c "sleep 60; $OV $D --provider cpu --run ov-venv-cpu-ep"
run bash -c "sleep 60; $OV $D --provider openvino:CPU --run ov-cpu"
run bash -c "sleep 60; $OV $D --provider openvino:GPU --run ov-igpu"
A="$PY scripts/ami_g2b.py"
run $A --variant baseline --set-name subset --meetings IS1009a IS1009c ES2004b TS3003a
run $A --variant pin-spin --set-name subset --meetings IS1009a IS1009c ES2004b TS3003a
run $A --variant pin-spin --compare subset
run $A --variant pin-spin --gate4a
if $PY -c "import json,sys; sys.exit(0 if json.load(open('reports/g2b/ami-subset.json'))['clean'] else 1)"; then
  run $A --variant pin-spin --set-name full --meetings ALL
else
  step=$((step + 1)); echo "=== step $step: subset NOT clean: full 16 not run (stop rule)"
fi
echo "=== protocol done $(date '+%F %T')"
