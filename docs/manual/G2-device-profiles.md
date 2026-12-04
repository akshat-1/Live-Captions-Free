# G2 manual checks: device profiles on other machines

The `gpu-lite` branch was measured on one machine (RTX 3050 Laptop 6 GB, i5-13420H, Arch Linux). These
steps repeat the measurements elsewhere. Paste the printed tables (or the JSON files) back.

Setup: `./start.sh --setup-only` (or `start.bat -SetupOnly` on Windows), then activate the venv
(`.venv-lcf` or `.venv`).

## 1. Per-stage profile (every machine, ~5 min)

```bash
python -m lcf.bench.profile --seconds 60 --out reports/profile-$(hostname).json
```

Needs `testdata/ES2004a.Mix-Headset.wav` (see `testdata/README.md`). Paste the table it prints.
Without an NVIDIA GPU, only the CPU stages run.

## 2. Windows or Linux PC with an NVIDIA GPU (any size)

```bash
# which profile does auto pick, and what does it use?
lcf-daemon -v 2>&1 | grep -i -E "profile|CPU|GPU memory"      # Ctrl+C after "listening"
# 5-minute real-time gate, both profiles
lcf-bench asr-diar --clip testdata/ES2004a.Mix-Headset.wav --rttm testdata/ES2004a.rttm \
  --start 240 --duration 300 --asr-device cuda --diar-device cuda
lcf-bench asr-diar --clip testdata/ES2004a.Mix-Headset.wav --rttm testdata/ES2004a.rttm \
  --start 240 --duration 300 --asr-device cuda --diar-device cpu
```

Paste: both Gate 2 tables, plus the `clip.guessed_share` and `run.diar_step_ms_p95` fields from
each report JSON.

## 3. CPU-only laptop (no NVIDIA GPU)

Nothing changed for this tier (still sherpa-onnx, INT8). Same `lcf-bench asr-diar` command with
`--asr-device cpu --diar-device cpu`; paste the table and `lscpu | grep "Model name"` (Windows:
the CPU name from Task Manager).

## 4. Apple Silicon Mac

No CUDA, so `auto` keeps the CPU path (unchanged). Run step 1 and step 3. CoreML is milestone G6.

## What to look for

| Field | Expected on this branch |
|---|---|
| GPU memory, `gpu` profile | ~2.0 GB (was ~2.9 GB) |
| GPU memory, `gpu-lite` | ~1.5 GB |
| `guessed_share` | ≤ 0.03 (higher means fusion stopped waiting for the diarizer: raise `[fusion] max_wait_ms`) |
| speaker-labelled line p95 | `gpu` ≤ 1.8 s, `gpu-lite` ≤ 2.5 s |
