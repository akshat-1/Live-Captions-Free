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

## Live captions on the desktop (Milestone 3)
```bash
lcf-daemon                     # 1. background service: loads the models once (port 8765, or the
                               #    next free one if another program has it - clients find it)
lcf-overlay                    # 2. floating caption bar (click-through, stays above fullscreen video)
lcf-ctl install-shortcuts      # 3. once: KDE keys Meta+Ctrl+C show/hide, +P pause, +U unlock to move
```
Then click **•••** on the caption bar (or the bar itself, when nothing is attached): pick an app
from the list of everything playing audio, turn your microphone on as "You", pause, change the
text size or save the transcript. Drag the dots on the bar's left edge to move it; it docks to
the attached app's window and follows it into fullscreen. The same controls from a terminal:
```bash
lcf-ctl list                               # apps playing audio, mics, attached feeds
lcf-ctl attach --app firedragon            # switch captions to an app (no model reload, < 1 s)
lcf-ctl attach --mic --keep                # add your microphone as "You" (for calls)
lcf-ctl attach --url https://…/live.m3u8   # or --file talk.mp4
lcf-ctl pause | resume | detach
lcf-ctl export --format srt -o talk.srt    # md | srt | vtt; every session is saved in SQLite
lcf-ctl sessions                           # saved sessions
```
**Browser extension** (`extension/`): build with `python3 extension/build.py`, then
* Firefox / FireDragon / LibreWolf: `about:debugging` → *This Firefox* → *Load Temporary Add-on* →
  `extension/dist/firefox/manifest.json`.
* Chrome: `chrome://extensions` → *Developer mode* → *Load unpacked* → `extension/dist/chrome`.

Click the toolbar icon (or Alt+Shift+C) → *Caption this tab*. Captions also appear **inside the
page**, including in fullscreen video. In Firefox-family browsers the audio is taken from the tab's
own PipeWire stream; in Chrome via `tabCapture` (the tab stays audible).

If KDE's "Rounded Corners" effect draws an outline around the bar, add `lcf-overlay` to that
effect's exclusions.

## Tests and milestone gates
```bash
.venv-lcf/bin/python -m pytest                      # unit + smoke tests
lcf-bench ingest --minutes 10 --file testdata/ES2004a.Mix-Headset.wav --app firefox   # Gate 1
lcf-bench ingest --isolation                         # Gate 1: other apps' sounds never leak in
lcf-bench asr-diar --clip testdata/ES2004a.Mix-Headset.wav --rttm testdata/ES2004a.rttm \
    --start 240 --duration 300 --silence testdata/silence_music.wav                  # Gate 2
lcf-bench live --minutes 20                          # Gate 3: record a live session on lcf-daemon
lcf-bench live --minutes 6 --switch app:firedragon --switch file:talk.mp4 --switch app:zoom
```
Test audio: see [`testdata/README.md`](testdata/README.md). Results so far: [`docs/results.md`](docs/results.md).

## Layout
```
lcf/sources/   capture: file replay, ffmpeg streams, PipeWire per-app + mic
lcf/vad/       Silero voice gate (pre-roll, hangover)
lcf/asr/       streaming speech-to-text adapters (one per model family)
lcf/diar/      streaming Sortformer + incremental features
lcf/fusion/    word↔speaker alignment, anti-flicker, Tentative/Commit/Relabel
lcf/sinks/     terminal view, JSONL log, SQLite sessions
lcf/server/    lcf-daemon: WebSocket service, feed switching, browser audio input
lcf/overlay/   floating caption bar (PySide6, Wayland layer-shell)
lcf/export.py  Markdown / SRT / VTT export
lcf/bench/     metrics + gate runners
extension/     browser extension (Firefox family + Chrome), in-page captions
config/        default.toml (all tunables), models.toml (language → model)
```
