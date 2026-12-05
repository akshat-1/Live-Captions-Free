#!/bin/bash
# G2b round 2 protocol (docs/manual/G2b-gate.md, round 2). Usage: scripts/run_g2b_protocol_r2.sh [first-step]
# Lines starting with "===" are for the person at the laptop (unplug / plug in / turbo).
set -u
cd "$(dirname "$0")/.."
PY=.venv-lcf/bin/python
G="$PY scripts/gate_g2b_r2.py"
START=${1:-1}
step=0
ac() { cat /sys/class/power_supply/ADP1/online 2>/dev/null; }
pct() { cat /sys/class/power_supply/BAT0/capacity 2>/dev/null; }
turbo() { [ "$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null)" == "0" ] && echo on || echo off; }
# wait_state <want_ac 0|1> <min_pct> <turbo on|off|any> <message>: poll until true (max 4 h)
wait_state() {
  local want=$1 minp=$2 tb=$3 msg=$4 last="" t=0
  while :; do
    local cur="mains=$(ac) charge=$(pct)% turbo=$(turbo)"
    if [ "$(ac)" == "$want" ] && [ "$(pct)" -ge "$minp" ] && { [ "$tb" == any ] || [ "$(turbo)" == "$tb" ]; }; then
      echo "=== ready: $cur ($(date '+%T'))"; return 0
    fi
    if [ "$cur" != "$last" ]; then echo "=== WAITING: $msg  [now: $cur] ($(date '+%T'))"; last=$cur; fi
    sleep 10; t=$((t + 10))
    [ $t -ge 14400 ] && { echo "=== gave up waiting after 4 h"; exit 1; }
  done
}
stop_check() { $G --stop-check "$1" || { echo "=== protocol stopped by the stop rule ($(date '+%F %T'))"; exit 2; }; }
step_run() {   # step_run <run-name> <args...>
  step=$((step + 1))
  [ "$step" -lt "$START" ] && return 0
  local name=$1; shift
  echo "=== step $step: $name ($(date '+%F %T'))"
  $G --run "$name" "$@"
  echo "=== step $step exit $? ($(date '+%F %T'))"
  stop_check "$name"
}
pre() { step=$((step + 1)); [ "$step" -ge "$START" ]; }

# ---- battery ---------------------------------------------------------------------------------
if pre; then wait_state 0 90 off "charge to >= 90 %, then UNPLUG the charger (turbo must be off = auto-cpufreq default)"; fi
step=$((step - 1)); step_run batt-turbo-off --gate battery --min-start-pct 90 --turbo off
if pre; then wait_state 0 60 on "need >= 60 % (plug in to charge if lower), turbo ON: run  sudo auto-cpufreq --turbo always  then UNPLUG"; fi
step=$((step - 1)); step_run batt-turbo-on --gate battery --min-start-pct 60 --turbo on
if pre; then
  echo "=== turbo back to normal now: sudo auto-cpufreq --turbo auto"
  wait_state 0 45 off "need >= 45 % and turbo off (sudo auto-cpufreq --turbo auto), charger UNPLUGGED; you will be asked to plug in at minute 10"
fi
step=$((step - 1)); step_run batt-plugin --gate battery --min-start-pct 45 --turbo off --plugin-at 600

# ---- AC --------------------------------------------------------------------------------------
if pre; then
  wait_state 1 0 any "PLUG THE CHARGER IN for the rest of the protocol"
  [ -r /sys/class/powercap/intel-rapl:0/energy_uj ] || echo "=== package energy not readable: run  sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj  (until reboot)"
  for i in $(seq 1 180); do [ -r /sys/class/powercap/intel-rapl:0/energy_uj ] && break; sleep 10; done
fi
step=$((step - 1))
step_run pin-spin-r2-1 --variant default
step_run baseline-r2-1 --variant baseline
step_run pin-nospin-r2-1 --variant pin-nospin
step_run pin-spin-r2-2 --variant default
step_run baseline-r2-2 --variant baseline
step_run pin-nospin-r2-2 --variant pin-nospin
step_run pin-spin-r2-3 --variant default
step_run pin-spin-60min --variant default --clip long60
step_run pauses-r2 --variant default --clip pauses
if pre; then $G --rescore > /dev/null; echo "=== step $step exit 0 (rescored)"; fi

A="$PY scripts/ami_g2b.py --r2"
M4="IS1009a IS1009c ES2004b TS3003a"
amistep() { step=$((step + 1)); [ "$step" -lt "$START" ] && return 0; echo "=== step $step: $* ($(date '+%F %T'))"; "$@"; echo "=== step $step exit $? ($(date '+%F %T'))"; }
amistep $A --variant baseline --set-name subset-r2 --meetings $M4
amistep $A --variant default --set-name subset-r2 --meetings $M4
amistep $A --variant default --compare subset-r2
if [ "$step" -ge "$START" ] && ! $PY -c "import json,sys; sys.exit(0 if json.load(open('reports/g2b/ami-subset-r2.json'))['clean'] else 1)"; then
  echo "=== STOP RULE: AMI subset not clean; full 16 and Gate 4a not run"; exit 2
fi
amistep $A --variant default --gate4a
amistep $A --variant default --set-name full-r2 --meetings ALL
echo "=== protocol done $(date '+%F %T')"
