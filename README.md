<div align="center">

# Live Captions Free

**Real-time, speaker-labelled captions for any video, call, stream or file — running entirely on your own computer.**

![Platform](https://img.shields.io/badge/platform-Linux%20(PipeWire)-informational)
![Python](https://img.shields.io/badge/python-3.11-blue)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20%E2%89%A5%206%20GB-76b900)
![Offline](https://img.shields.io/badge/cloud-none-success)
![Status](https://img.shields.io/badge/status-beta-orange)

[Features](#features) · [Quick start](#quick-start) · [Usage](#usage) · [Browser extension](#browser-extension) · [Configuration](#configuration) · [Troubleshooting](#troubleshooting) · [How it works](#how-it-works)

</div>

---

Live Captions Free listens to one application (a YouTube tab, a Zoom call, a media player, a live
stream) and shows **what is being said and who is saying it**, in a floating caption bar that stays
on top of everything, including fullscreen video. Speech recognition, speaker separation and
transcript storage all happen locally; no audio or text ever leaves your machine.

```
  ┌──────────────────────────────────────────────────────────────┐
  ⋮  Speaker 1  So the first thing we looked at was battery life. •••
  ⋮  Speaker 2  Right, and it lasted almost two days.
  ⋮  Which honestly surprised me because…
  └──────────────────────────────────────────────────────────────┘
```

## Features

- **Who said what** — every caption line carries a speaker label (up to 4 speakers at once),
  including when people talk over each other. Add your microphone and your own words appear as **You**.
- **Names that stick** — click a speaker's label to name them; their voice is remembered (locally)
  and recognised automatically in later videos and calls.
- **Fast** — a "speaking…" marker within ~0.1 s (p95 0.46 s) of speech starting, live words in
  about a second, the speaker-labelled line within 1.5 s.
- **Captions anything** — any app playing audio (browser tabs, Zoom, Discord, mpv, VLC…), stream
  URLs (HLS / RTSP / RTMP), local files, and your microphone. Only the chosen app is heard: system
  sounds and other apps are never captioned.
- **Floating caption bar** — minimal, click-through, stays above fullscreen video (Wayland
  layer-shell), docks to the bottom of the captioned app's window and follows it.
- **Switch feeds instantly** — pick another app from the bar; models stay loaded (≈ 0.02 s switch).
- **Browser extension** — "Caption this tab" for Firefox-family browsers and Chrome, with captions
  drawn *inside* the page so they stay visible in fullscreen web video.
- **Saved transcripts** — every session is stored locally and exports to **Markdown**, **SRT** or
  **WebVTT** with speaker tags.
- **Your words** — add names, products and jargon so they are spelled right.
- **No echo** — using the microphone without headphones? The call's own audio coming back through
  the mic is not captioned twice.
- **Searchable transcript** — a side panel with the whole session: search, filter by speaker.
- **7 languages** — English, Deutsch, Español, Français, Русский, 한국어, 中文 + English; switch
  from the bar, the model downloads once.
- **No hallucinated text** — silence and music produce no captions.
- **Light on the GPU** — under 3 GB of VRAM, so video playback and calls stay smooth on a 6 GB card;
  falls back to the CPU automatically when the GPU is busy.

## Requirements

| | Minimum | Tested on |
|---|---|---|
| OS | Linux with **PipeWire** (Wayland or X11) | Arch-based, KDE Plasma 6 Wayland, PipeWire 1.6 |
| GPU | NVIDIA, **≥ 6 GB**, driver supporting **CUDA 13** | RTX 3050 Laptop 6 GB |
| CPU-only | possible, but the speech model needs a fast many-core CPU to keep up in real time | Xeon Gold 6248, 16 cores |
| Python | **3.11** (engine) · system Python with **PySide6** (caption bar) | 3.11.14 · 3.14 + PySide6 6.11 |
| Tools | `ffmpeg`, `pw-record` / `pw-dump` (PipeWire utilities) | |
| Disk | ~2 GB for models | |

The best experience (always-on-top over fullscreen, window docking, global shortcuts) is on
**KDE Plasma (Wayland)**. Other desktops work with a regular always-on-top window.

## Quick start

One script sets everything up on the first run (Python environment, packages, ~1.1 GB of models)
and then starts the captioning service and the caption bar. Later runs just launch.

| | |
|---|---|
| Linux / macOS | `./start.sh` |
| Windows | double-click `start.bat` (or run `.\start.bat` in a terminal) |

It needs Python 3.11 or 3.12 (or [uv](https://docs.astral.sh/uv/)). It runs on the CPU unless the
CUDA build of sherpa-onnx is installed (see the GPU setup below). Close the caption bar to stop everything. Options:
`--cpu` / `--gpu`, `--setup-only`, `--no-overlay`, and `-- <lcf-daemon args>` (Windows: `-Cpu`,
`-Gpu`, `-SetupOnly`, `-NoOverlay`, `-DaemonArgs "--mic"`). The service log goes to `logs/daemon.log`.
On macOS, allow **Screen & System Audio Recording** for your terminal the first time.

### Manual setup with the GPU (Linux)

```bash
# 1. Get the code
git clone https://github.com/akshat-1/Live-Captions-Free.git
cd Live-Captions-Free

# 2. Create the environment (uv: https://docs.astral.sh/uv/)
uv venv --python 3.11 .venv-lcf
uv pip install --python .venv-lcf -e . \
  "sherpa-onnx==2.0.3+cuda13.cudnn9.onnxruntime1.28.2" \
  -f https://k2-fsa.github.io/sherpa/onnx/cuda.html
# CUDA 13 + cuDNN 9 runtime libraries (skip if you already have a CUDA 13 PyTorch env to point at)
uv pip install --python .venv-lcf "nvidia-cuda-runtime>=13,<14" "nvidia-cublas>=13,<14" \
  "nvidia-cuda-nvrtc>=13,<14" "nvidia-nvjitlink>=13,<14" "nvidia-cufft>=12,<13" \
  "nvidia-curand>=10.4,<11" "nvidia-cudnn-cu13>=9,<10"

# 3. Download the models (once; everything runs offline afterwards)
.venv-lcf/bin/lcf-models fetch          # ~2 GB, or `fetch --cpu-only` for ~1.1 GB

# 4. Caption bar dependency (system Python)
sudo pacman -S pyside6                  # Debian/Ubuntu: sudo apt install python3-pyside6.qtwidgets
                                        # Fedora: sudo dnf install python3-pyside6
```

Point the engine at the CUDA libraries you installed (see [Configuration](#configuration)), then:

```bash
source .venv-lcf/bin/activate
lcf-daemon          # terminal 1: the captioning service (keeps the models loaded)
lcf-overlay         # terminal 2: the floating caption bar
```

Click **Choose what to caption** on the bar, pick the app that is playing audio — done.

## Usage

### The caption bar

| Action | How |
|---|---|
| Choose what to caption | click **•••** on the bar (or the bar itself when nothing is attached) |
| Caption yourself as "You" | **•••** → *My microphone* → pick a microphone |
| Name a speaker | click their label (e.g. *Speaker 2*) → type a name; recognised next time too |
| Search what was said | **•••** → *Transcript…* (or **Meta+Ctrl+T**) |
| Names, products, jargon | **•••** → *Custom words…* (one per line) |
| Language | **•••** → *Language* → pick one (downloads once if needed) |
| Move the bar | drag the **dots** on its left edge up or down · double-click them to reset |
| Pause / stop | **•••** → *Pause* / *Stop captioning* |
| Text size | **•••** → *Text size* |
| Save the transcript | **•••** → *Save transcript* → Markdown / SRT / WebVTT |
| Hide / show | **•••** → *Hide captions*, the tray icon, or **Meta+Ctrl+C** |

Everything except the dots and the **•••** button is click-through, so the bar never blocks the
video controls under it. When a feed is attached, the bar docks to the bottom of that app's window
and follows it when it moves, resizes or goes fullscreen. When nobody is speaking (or the video is
paused) it shrinks to a small pill.

### Global shortcuts (KDE)

```bash
lcf-ctl install-shortcuts
```

| Shortcut | Action |
|---|---|
| **Meta+Ctrl+C** | show / hide captions |
| **Meta+Ctrl+P** | pause / resume |
| **Meta+Ctrl+U** | unlock the bar to move / resize it |
| **Meta+Ctrl+T** | transcript panel |

Change them in *System Settings → Keyboard → Shortcuts* (search "Live captions").

### Command line

`lcf-ctl` controls a running `lcf-daemon`:

```bash
lcf-ctl list                              # apps playing audio, microphones, attached feeds
lcf-ctl attach --app firefox              # caption an app (name, PID, or the title shown by `list`)
lcf-ctl attach --mic --keep               # add your microphone as "You", keep the current feed
lcf-ctl attach --url https://…/live.m3u8  # a live stream (HLS / RTSP / RTMP / device)
lcf-ctl attach --file talk.mp4            # a local file, played in real time
lcf-ctl pause | resume | detach
lcf-ctl overlay toggle | menu | transcript | bigger | smaller
lcf-ctl watch                             # print finished caption lines in the terminal
lcf-ctl lang                              # languages; `lcf-ctl lang de` switches (downloads once)
lcf-ctl vocab add Akshat Kubernetes       # custom words (list | add | remove | clear)
lcf-ctl voices                            # saved speaker voices; `lcf-ctl voices forget Alex`
```

#### Speaker names

Click a speaker's label on the bar (or **•••** → *Speakers*) and type a name. From then on:
- the name replaces "Speaker N" in the bar, the transcript panel and exported files;
- the person's voice is saved (a voice fingerprint, stored only on this computer) and, in later
  sessions, recognised after about 2–3 seconds of them speaking on their own;
- an unknown voice stays "Speaker N": recognition is deliberately conservative.

Saved voices: **•••** → *Saved voices* → click one to forget it.

#### Echo guard

With your microphone attached and no headphones, the remote speakers' voices come out of your
speakers and back into the mic. Once the guard has heard this happen (about a second of the call
playing), it mutes the mic whenever it only carries that echo; when you talk, you are captioned as
usual. Turn it off with `[echo] enabled = false`.

Transcripts:

```bash
lcf-ctl sessions                                    # list saved sessions
lcf-ctl export --format md  -o meeting.md           # last session as Markdown
lcf-ctl export --format srt -o talk.srt             # subtitles for a recording
lcf-ctl export --format vtt --session 20261201-2108 # a specific session (id prefix)
```

Sessions are stored in `~/.local/share/lcf/sessions.db` (SQLite).

### Terminal-only mode

Without the service or the bar, `lcf-engine` captions one feed straight in the terminal:

```bash
lcf-capture --list                  # which apps are playing audio
lcf-engine --app firefox            # one app
lcf-engine --app zoom --mic         # a call: remote speakers + you as "You"
lcf-engine --file talk.mp4          # replay a file in real time (--speed 0 = as fast as possible)
lcf-engine --url rtsp://camera/stream
```

Useful flags: `--cpu`, `--asr-device cpu`, `--no-diar`, `--plain`, `--config my.toml`.

## Browser extension

The extension adds a **Caption this tab** button and shows captions inside the page, so they stay
visible in fullscreen web video.

```bash
python3 extension/build.py        # creates extension/dist/firefox and extension/dist/chrome
```

| Browser | Install | Audio source |
|---|---|---|
| Firefox, LibreWolf, FireDragon | `about:debugging` → *This Firefox* → *Load Temporary Add-on…* → `extension/dist/firefox/manifest.json` | the tab's own PipeWire stream (Firefox has no tab-capture API) |
| Chrome / Chromium | `chrome://extensions` → *Developer mode* → *Load unpacked* → `extension/dist/chrome` | `tabCapture`; the tab stays audible |

Then click the toolbar icon (or **Alt+Shift+C**) → **Caption this tab**. `lcf-daemon` must be
running. Temporary Firefox add-ons are removed when the browser restarts; load it again, or sign
it through addons.mozilla.org for permanent use.

## Configuration

All settings live in [`config/default.toml`](config/default.toml). Override any of them in your own
file and pass it with `--config my.toml` (or `LCF_CONFIG=my.toml`):

```toml
[runtime]
# Folders containing the CUDA 13 + cuDNN 9 libraries (e.g. from the nvidia-* pip packages above,
# or an existing PyTorch environment)
cuda_lib_dirs = [
  "~/Live-Captions-Free/.venv-lcf/lib/python3.11/site-packages/nvidia/cu13/lib",
  "~/Live-Captions-Free/.venv-lcf/lib/python3.11/site-packages/nvidia/cudnn/lib",
]

[vad]
threshold_on = 0.30     # lower = reacts to quieter speech; raise if noise triggers captions

[fusion]
local_speaker_name = "You"

[server]
port = 8765             # if taken, the next free port is used automatically
```

| Section | What it controls |
|---|---|
| `[runtime]` | language, model folder, CUDA library folders, VRAM limit |
| `[audio]` | buffering and clock-drift correction |
| `[vad]` | voice detection thresholds, pre-roll, hangover |
| `[asr]` | speech model device, chunk size, threads |
| `[diar]` | speaker model device and streaming profile |
| `[fusion]` | how long to wait for speaker evidence, anti-flicker, line breaks |
| `[server]` | daemon port, allowed browser origins, session database |

The caption bar remembers its own position and text size in `~/.config/lcf/overlay.json`.

## Performance

Measured on an RTX 3050 Laptop (6 GB), full details in [`docs/results.md`](docs/results.md).

| | Result | Target |
|---|---|---|
| "Speaking…" marker after speech starts (p95) | 0.46 s | ≤ 0.5 s |
| Speaker-labelled caption after a word ends (p95) | 1.47 s | ≤ 1.8 s |
| Words given the right speaker — AMI meeting corpus, 16 test meetings | 93.7 % | ≥ 85 % |
| Captions produced from 6 min of silence and music | 0 words | 0 |
| Peak GPU memory (speech + speaker models) | 2.9 GB | ≤ 4.2 GB |
| Engine lag during a 20-minute live session (p95) | 105 ms | < 300 ms |
| Switching to another feed | 0.04 s | < 1 s |

Known limits: up to **4 simultaneous speakers**; two very similar voices are sometimes confused
(2 of 16 test meetings scored ~72 %); speaker labels restart when you switch feeds (named voices
are recognised again); the numbers above are for English — other languages use smaller models.

## Troubleshooting

<details>
<summary><b>"address already in use" / the bar says "Captions are off"</b></summary>

Another program uses port 8765. `lcf-daemon` now picks the next free port automatically and tells
you which; the bar, `lcf-ctl` and the extension find it on their own. If it says *lcf-daemon is
already running*, use that one (or stop it first).
</details>

<details>
<summary><b>"only N MB GPU memory free … running on the CPU"</b></summary>

Another application (a game, a training job, a browser with heavy video) holds the GPU. Captions
still work on the CPU but may lag. Free the GPU and restart `lcf-daemon` for full speed.
</details>

<details>
<summary><b>No captions although the app is attached</b></summary>

Check the app is actually producing sound (`lcf-ctl list` shows it as *running*; a paused video
sends silence). Very quiet speakers can be picked up by lowering `[vad] threshold_on`.
</details>

<details>
<summary><b>A coloured outline around the caption bar (KDE)</b></summary>

That comes from the third-party KWin "Rounded Corners" effect. Add `lcf-overlay` to its exclusions.
</details>

<details>
<summary><b>"Caption this tab" in Firefox says it can't tell which stream is the tab</b></summary>

Several tabs are playing at once. Pause the others, or pick the right app from the bar's **•••** list.
</details>

<details>
<summary><b>The bar does not stay above fullscreen video</b></summary>

Always-on-top over fullscreen needs a compositor with the layer-shell protocol (KDE Plasma,
Sway, Hyprland…). On other desktops, use the browser extension's in-page captions for fullscreen.
</details>

## How it works

```
 app / tab / stream / file / mic
        │  (PipeWire per-app capture, ffmpeg, browser extension)
        ▼
 ┌─────────────────────────── lcf-daemon ───────────────────────────┐
 │  ring buffer + clock ──► voice detector ──► speech-to-text  ──┐  │
 │        │                  (Silero, CPU)     (Nemotron, GPU)   │  │
 │        └────────────────► speaker diarizer ───────────────────┤  │
 │                           (Sortformer, GPU)                   ▼  │
 │                                     fusion: word + speaker → captions
 └──────────────┬──────────────────────────┬────────────────────────┘
                │ WebSocket (localhost)    │ SQLite
        caption bar · browser extension    saved transcripts
```

1. **Capture** — audio from one application only (PipeWire), a stream, a file, or the browser; the
   microphone is a separate channel that is always "You".
2. **Speech-to-text** — NVIDIA *Nemotron Speech Streaming* (0.6 B, cache-aware streaming) turns
   speech into words every 160 ms; a voice detector keeps silence and music away from it.
3. **Who is speaking** — NVIDIA *Streaming Sortformer* runs **in parallel** on the same audio and
   estimates, every 80 ms, which of up to four speakers is talking.
4. **Fusion** — each word gets the speaker who talked most during it; an anti-flicker rule stops
   labels jumping mid-sentence; lines are published as fast grey *tentative* text, then
   speaker-labelled *commits*, with rare *relabels* when the speaker model changes its mind.

Everything runs on ONNX Runtime (no PyTorch at run time). Design decisions and their reasons:
[`docs/adr/0001-architecture.md`](docs/adr/0001-architecture.md) (engine) and
[`docs/adr/0002-live-feeds-overlay.md`](docs/adr/0002-live-feeds-overlay.md) (service, bar, extension).

## Privacy

- All processing is local. The service listens on `127.0.0.1` only.
- Web pages cannot connect to it: only this project's extensions and local programs are accepted.
- Transcripts are stored only in `~/.local/share/lcf/sessions.db`; delete the file to remove them.
- Nothing is uploaded, and there is no telemetry.

## Development

```bash
uv pip install --python .venv-lcf -e ".[dev]"
.venv-lcf/bin/python -m pytest                 # unit, integration and smoke tests
```

Benchmarks ("gates") reproduce the numbers above; test audio is described in
[`testdata/README.md`](testdata/README.md):

```bash
lcf-bench ingest --minutes 10 --file testdata/ES2004a.Mix-Headset.wav    # capture reliability
lcf-bench asr-diar --clip testdata/ES2004a.Mix-Headset.wav --rttm testdata/ES2004a.rttm \
    --start 240 --duration 300 --silence testdata/silence_music.wav    # latency + accuracy
lcf-bench live --minutes 20                                            # a live session on lcf-daemon
```

<details>
<summary>Project layout</summary>

```
lcf/sources/   capture: file replay, ffmpeg streams, PipeWire per-app + mic, browser audio
lcf/vad/       Silero voice gate
lcf/asr/       streaming speech-to-text adapters (one per model family)
lcf/diar/      streaming Sortformer (+ worker process on the GPU)
lcf/fusion/    word ↔ speaker alignment, anti-flicker, tentative / commit / relabel
lcf/server/    lcf-daemon: WebSocket service, feed switching, port discovery
lcf/overlay/   caption bar (PySide6, Wayland layer-shell, window docking)
lcf/sinks/     terminal view, JSONL log, SQLite sessions
lcf/export.py  Markdown / SRT / VTT export
lcf/bench/     metrics and benchmark gates
extension/     browser extension (Firefox family + Chrome)
config/        default.toml (all settings), models.toml (language → model)
docs/          architecture decisions, results, plans
```
</details>

Adding a language is a config entry in [`config/models.toml`](config/models.toml) (plus, at most,
one adapter class implementing `StreamingASREngine`).

## Roadmap

- [x] Per-app capture, streaming speech-to-text, streaming speaker labels
- [x] Floating caption bar, feed switching, browser extension, saved transcripts
- [x] Click a speaker label to name them, and recognise them in future sessions
- [x] Custom vocabulary (names, jargon) — English
- [x] Echo guard for microphone use without headphones
- [x] Searchable transcript panel
- [x] More languages: Deutsch, Español, Français, Русский, 한국어, 中文 + English
- [ ] One multilingual model with automatic language detection (NVIDIA Nemotron 3.5, 40 locales)
- [ ] Hindi and other Indian languages
- [ ] Custom vocabulary for languages other than English

## Acknowledgements

Built on [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx),
[ONNX Runtime](https://onnxruntime.ai), NVIDIA's
[Nemotron Speech Streaming](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) and
[Streaming Sortformer](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) models,
[Silero VAD](https://github.com/snakers4/silero-vad), NeMo TitaNet (voice fingerprints), the
sherpa-onnx streaming Zipformer models (other languages), PipeWire, and Qt / PySide6. Accuracy is
measured on the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/).

## License

A license for this code has not been chosen yet. The speech, speaker and voice-detection models
are distributed by their authors under their own licenses — see each model's page before
redistributing them.
