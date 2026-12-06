#!/usr/bin/env bash
# Live-Captions-Free quick start (Linux / macOS): first run sets everything up, then it launches.
#
#   ./start.sh                 set up if needed, start the captioning service + caption bar
#   ./start.sh --cpu | --gpu   force CPU or GPU (default: GPU if the CUDA build is installed, else CPU)
#   ./start.sh --setup-only    only install + download models
#   ./start.sh --no-overlay    service only (use the browser extension / lcf-ctl)
#   ./start.sh --skip-checks   skip the system checks (lcf-doctor) during setup
#   ./start.sh -- --mic        anything after -- goes to lcf-daemon
#
# Environment: LCF_VENV (default .venv-lcf if present, else .venv), LCF_PYTHON (interpreter to use).
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD

MODE=auto; SETUP_ONLY=0; OVERLAY=1; CHECKS=1; DAEMON_ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) MODE=cpu ;;
    --gpu) MODE=gpu ;;
    --setup-only) SETUP_ONLY=1 ;;
    --no-overlay) OVERLAY=0 ;;
    --skip-checks) CHECKS=0 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    --) shift; DAEMON_ARGS=("$@"); break ;;
    *) echo "unknown option: $1 (see --help)"; exit 2 ;;
  esac
  shift
done

say() { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }
OS=$(uname -s)

# 1. Python 3.11 - 3.14 environment ------------------------------------------------------------
VENV=${LCF_VENV:-}
if [ -z "$VENV" ]; then
  if [ -d .venv-lcf ]; then VENV=.venv-lcf; else VENV=.venv; fi
fi
PY=$VENV/bin/python
if [ ! -x "$PY" ]; then
  BASE=${LCF_PYTHON:-}
  if [ -z "$BASE" ]; then
    for c in python3.12 python3.13 python3.14 python3.11 python3; do
      if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(not (3,11) <= sys.version_info[:2] <= (3,14))'; then
        BASE=$(command -v "$c"); break
      fi
    done
  fi
  # first run: check the system before installing anything (standard library only)
  if [ "$CHECKS" = 1 ]; then
    GPUFLAG=(); [ "$MODE" = gpu ] && GPUFLAG=(--gpu)
    if [ -n "$BASE" ]; then
      "$BASE" -m lcf.doctor --stage preflight ${GPUFLAG[@]+"${GPUFLAG[@]}"} || die "the system check failed (see above). Fix the FAIL items, or run with --skip-checks."
    elif command -v uv >/dev/null && command -v python3 >/dev/null; then
      python3 -m lcf.doctor --stage preflight --python-from-uv ${GPUFLAG[@]+"${GPUFLAG[@]}"} || die "the system check failed (see above). Fix the FAIL items, or run with --skip-checks."
    fi
  fi
  if [ -n "$BASE" ]; then
    say "creating $VENV with $("$BASE" --version)"
    "$BASE" -m venv "$VENV"
  elif command -v uv >/dev/null; then
    say "creating $VENV with uv (Python 3.12)"
    uv venv --python 3.12 "$VENV"
    "$VENV/bin/python" -m ensurepip -q 2>/dev/null || uv pip install --python "$VENV/bin/python" -q pip
  else
    die "Python 3.11 to 3.14 is needed. Install it (macOS: brew install python@3.12; Linux: your package manager), or install uv: https://docs.astral.sh/uv/"
  fi
fi

# 2. Install / update the package when pyproject.toml changed ----------------------------------
EXTRAS=""
if [ "$OS" = Darwin ]; then
  EXTRAS="[overlay]"
elif [ "$OVERLAY" = 1 ] && ! "$PY" -c 'import PySide6' 2>/dev/null; then
  # Linux: the distro's PySide6 matches the desktop Qt (Wayland layer-shell); lcf-overlay uses it.
  if ! /usr/bin/python3 -c 'import PySide6' 2>/dev/null; then
    say "no system PySide6 found; installing the pip one (for the best KDE/Wayland bar install your distro's pyside6 package)"
    EXTRAS="[overlay]"
  fi
fi
STAMP="$VENV/.lcf-installed"
WANT="$( (cat pyproject.toml; echo "$EXTRAS") | cksum)"
if [ ! -f "$STAMP" ] || [ "$(cat "$STAMP")" != "$WANT" ]; then
  say "installing Live-Captions-Free$EXTRAS (first run takes a few minutes)"
  if "$PY" -m pip --version >/dev/null 2>&1; then
    PIP=("$PY" -m pip install)
    "$PY" -m pip install -q --upgrade pip
  elif command -v uv >/dev/null; then
    PIP=(uv pip install --python "$PY")       # a venv made by uv has no pip
  else
    "$PY" -m ensurepip -q || die "$VENV has no pip; delete it and run again"
    PIP=("$PY" -m pip install)
  fi
  PYTHONWARNINGS=ignore "${PIP[@]}" -q -e ".$EXTRAS" || die "install failed (see above)"
  echo "$WANT" > "$STAMP"
fi

# 3. CPU or GPU ---------------------------------------------------------------------------------
if [ "$MODE" = auto ]; then
  if "$PY" -c 'import importlib.metadata as m, sys; sys.exit("cuda" not in m.version("sherpa-onnx"))' 2>/dev/null; then
    MODE=gpu
  else
    MODE=cpu
  fi
fi
if [ "$MODE" = gpu ] && [ "$OS" = Darwin ]; then
  say "macOS has no CUDA; using the CPU"; MODE=cpu
fi
say "running on the $MODE"

# 4. Models (downloads once, ~1.1 GB on CPU / ~2 GB with GPU; skipped when present) -------------
if [ "$MODE" = cpu ]; then
  "$VENV/bin/lcf-models" fetch --cpu-only || die "model download failed (see above); run again to resume"
else
  # the GPU speech model is converted to fp16 once, which needs onnx
  if ! "$PY" -c 'import onnx, onnxconverter_common' 2>/dev/null; then
    if "$PY" -m pip --version >/dev/null 2>&1; then "$PY" -m pip install -q "onnx>=1.16" "onnxconverter-common>=1.14"
    else uv pip install --python "$PY" -q "onnx>=1.16" "onnxconverter-common>=1.14"; fi
  fi
  "$VENV/bin/lcf-models" fetch || die "model download failed (see above); run again to resume"
fi

if [ "$OS" = Linux ] && ! command -v pw-record >/dev/null; then
  say "warning: pw-record not found — install PipeWire's tools (pipewire / pipewire-utils) to caption apps"
fi
if [ "$CHECKS" = 1 ] && [ ! -f "$VENV/.lcf-checked" -o "$SETUP_ONLY" = 1 ]; then
  say "checking the system"
  "$VENV/bin/lcf-doctor" --no-network || die "the system check failed (see above). Fix the FAIL items, or run with --skip-checks."
  touch "$VENV/.lcf-checked"
fi
[ "$SETUP_ONLY" = 1 ] && { say "setup done. Run ./start.sh to launch."; exit 0; }

# 5. Launch: service in the background (unless one is running), caption bar in front ------------
RUNNING=$("$PY" -c 'from lcf.server import discover; p = discover.read(); print(p or "")')
DAEMON_PID=""
if [ -n "$RUNNING" ]; then
  say "captioning service already running on port $RUNNING"
else
  mkdir -p logs
  ARGS=()
  [ "$MODE" = cpu ] && ARGS+=(--cpu)
  say "starting the captioning service (log: logs/daemon.log)"
  # ${a[@]+...}: empty arrays are "unbound" under set -u in macOS's bash 3.2
  "$VENV/bin/lcf-daemon" ${ARGS[@]+"${ARGS[@]}"} ${DAEMON_ARGS[@]+"${DAEMON_ARGS[@]}"} > logs/daemon.log 2>&1 &
  DAEMON_PID=$!
  trap '[ -n "$DAEMON_PID" ] && kill "$DAEMON_PID" 2>/dev/null; wait 2>/dev/null' EXIT
  trap 'exit 130' INT TERM
fi

if [ "$OVERLAY" = 1 ]; then
  if [ "$OS" = Darwin ]; then
    say "macOS asks once for Screen & System Audio Recording permission (for your terminal) — allow it, then restart"
  fi
  say "opening the caption bar — click \"Choose what to caption\". Close the bar (or Ctrl+C) to stop."
  "$VENV/bin/lcf-overlay" || true
else
  say "service running. Ctrl+C to stop."
  [ -n "$DAEMON_PID" ] && wait "$DAEMON_PID"
fi
