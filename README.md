# Live-Captions-Free

Real-time captions that say **who** is speaking and **what** they said, for any video, call, stream
or file — running 100% on your own machine (no cloud). This repository currently contains the
**engine** (Milestones 1–2): audio capture, voice detection, streaming speech-to-text, streaming
speaker separation, and the logic that combines them, with captions shown in the terminal.
The floating caption overlay and the browser extension come next (Milestone 3).

## How it works (short version)
1. **Capture** one app's sound only (PipeWire), a stream URL / device (ffmpeg), a file replay, and
   optionally your microphone as a separate "You" channel.
2. A **voice detector** (Silero, CPU) passes only speech to the **speech-to-text** model
   (NVIDIA Nemotron Speech Streaming, GPU), which emits words every 160 ms.
3. **At the same time** a **speaker diarizer** (NVIDIA Streaming Sortformer, GPU) works out who is
   talking, frame by frame.
4. **Fusion** gives every word a speaker and publishes three kinds of update:
   grey *tentative* text (fast), white *committed* lines with a speaker tag, and rare *relabels*.

Details and the reasons behind each choice: [`docs/adr/0001-architecture.md`](docs/adr/0001-architecture.md).

## Setup (Linux, PipeWire, NVIDIA GPU with CUDA 13 drivers)
```bash
uv venv --python 3.11 .venv-lcf
uv pip install --python .venv-lcf -e ".[dev]" \
  "sherpa-onnx==2.0.3+cuda13.cudnn9.onnxruntime1.28.2" -f https://k2-fsa.github.io/sherpa/onnx/cuda.html
.venv-lcf/bin/lcf-models fetch          # downloads + prepares models into ~/.cache/lcf/models
```
CUDA 13 / cuDNN 9 libraries are loaded from the folders in `runtime.cuda_lib_dirs`
(`config/default.toml`); by default they're borrowed from an existing PyTorch venv.

## Use
```bash
lcf-capture --list                                   # which apps are playing audio right now
lcf-engine --app firefox                             # caption a browser tab's audio
lcf-engine --app zoom --mic                          # a call: remote people + you as "You"
lcf-engine --file talk.mp4                           # replay a file in real time
lcf-engine --url rtsp://camera/stream                # a live stream
lcf-engine --file talk.mp4 --speed 0 --plain         # as fast as possible, plain text output
```
Every session is logged as JSON lines in `logs/` (event format: `lcf/events.py`, version `lcf.v1`).
Useful flags: `--asr-device cpu`, `--diar-device cpu`, `--no-diar`, `--config my.toml`.

## Tests and milestone gates
```bash
.venv-lcf/bin/python -m pytest                      # unit + smoke tests
lcf-bench ingest --minutes 10 --file testdata/ES2004a.Mix-Headset.wav --app firefox   # Gate 1
lcf-bench ingest --isolation                         # Gate 1: other apps' sounds never leak in
lcf-bench asr-diar --clip testdata/ES2004a.Mix-Headset.wav --rttm testdata/ES2004a.rttm \
    --start 240 --duration 300 --silence testdata/silence_music.wav                  # Gate 2
```
Test audio: see [`testdata/README.md`](testdata/README.md). Results so far: [`docs/results.md`](docs/results.md).

## Layout
```
lcf/sources/   capture: file replay, ffmpeg streams, PipeWire per-app + mic
lcf/vad/       Silero voice gate (pre-roll, hangover)
lcf/asr/       streaming speech-to-text adapters (one per model family)
lcf/diar/      streaming Sortformer + incremental features
lcf/fusion/    word↔speaker alignment, anti-flicker, Tentative/Commit/Relabel
lcf/sinks/     terminal view, JSONL log
lcf/bench/     metrics + gate runners
config/        default.toml (all tunables), models.toml (language → model)
```
