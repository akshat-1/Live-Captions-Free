<div align="center">

# Live Captions Free

**Real-time, speaker-labelled captions for any video, call, stream or file — running entirely on your own computer.**

![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20Windows%20%7C%20macOS-informational)
![Python](https://img.shields.io/badge/python-3.11%20to%203.14-blue)
[![CI](https://github.com/akshat-1/Live-Captions-Free/actions/workflows/ci.yml/badge.svg)](https://github.com/akshat-1/Live-Captions-Free/actions/workflows/ci.yml)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%2C%202%20GB%20VRAM%20used-76b900)
![Offline](https://img.shields.io/badge/cloud-none-success)
![Status](https://img.shields.io/badge/status-beta-orange)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow)](LICENSE)

[Features](#features) · [Quick start](#quick-start) · [Usage](#usage) · [Browser extension](#browser-extension) · [Configuration](#configuration) · [Troubleshooting](#troubleshooting) · [How it works](#how-it-works)

</div>

---

Live Captions Free listens to one application (a YouTube tab, a Zoom call, a media player, a live
stream) and shows **what is being said and who is saying it**, in a floating caption bar that stays
on top of everything, including fullscreen video. Speech recognition, speaker separation and
transcript storage all happen locally; no audio or text ever leaves your machine.

<p align="center">
  <img src="docs/media/demo.gif" width="868" alt="Caption bar captioning a meeting: the user names two speakers Alex and Sam, then the language is switched to German and Spanish">
  <br><sub>Live on KDE Plasma (top: the step being shown, bottom: the real caption bar). Audio: AMI Meeting
  Corpus ES2004a (CC BY 4.0) and LibriVox readings (public domain). Names are typed in by the user. Reproduce with
  <code>scripts/demo.py</code>.</sub>
</p>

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
- **Floating caption bar** — minimal, click-through, stays above fullscreen video. Drag it
  anywhere on the screen (or onto another screen); on KDE it can optionally follow the captioned
  app's window.
- **Linux, Windows and macOS** — per-app capture with each system's own audio API (PipeWire,
  WASAPI process loopback, ScreenCaptureKit); one start script sets everything up.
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
- **Light on the GPU** — 2.0 GB of VRAM (1.5 GB with the `gpu-lite` profile), so video playback and
  calls stay smooth; moves models to the CPU automatically when the GPU is busy.

## Requirements

| | Linux | Windows | macOS |
|---|---|---|---|
| OS version | any with **PipeWire** (Wayland or X11) | **11** (Windows 10 only from build 20348) | **13 Ventura** or newer |
| Per-app capture | PipeWire (`pw-record`, `pw-dump`) | WASAPI process loopback | ScreenCaptureKit (asks for permission once) |
| Caption bar | distro **PySide6** (best: KDE Plasma Wayland) or pip PySide6 | pip PySide6 (installed by the script) | pip PySide6 (installed by the script) |
| Global shortcuts | KDE (`lcf-ctl install-shortcuts`) | built in (Ctrl+Alt+…) | — (use the bar's **•••** menu) |
| GPU | NVIDIA with **~2 GB free** (1.5 GB: `gpu-lite`), CUDA 13 driver (optional) | CPU (NVIDIA GPU possible, untested) | CPU (Apple Silicon or Intel) |

All systems: **Python 3.11 to 3.14**, ~1.1 GB of disk for the CPU models (~2 GB with the GPU
models). `ffmpeg` is used when installed, otherwise a bundled copy.

On the CPU, the speech model needs a reasonably fast multi-core CPU to keep up in real time; the
GPU path is the one measured in [Performance](#performance). Tested on: Arch-based Linux with KDE
Plasma 6 Wayland, PipeWire 1.6 and an RTX 3050 Laptop 6 GB. Windows and macOS are tested
automatically in CI (install, unit tests, captioning a recording on the CPU); live capture there
has not been tested on real machines as much yet.

## Quick start

Download the file for your system from the [latest release](https://github.com/akshat-1/Live-Captions-Free/releases/latest)
and unpack it, or clone the repository:

| Linux | macOS | Windows |
|---|---|---|
| `Live-Captions-Free-<version>-linux.tar.gz` | `Live-Captions-Free-<version>-macos.tar.gz` | `Live-Captions-Free-<version>-windows.zip` |

```bash
git clone https://github.com/akshat-1/Live-Captions-Free.git
cd Live-Captions-Free
```

The downloads don't contain the models (~1.1 GB on the CPU, ~2 GB with a GPU). The first run
downloads them from Hugging Face and GitHub, pinned to fixed versions and checked against their
SHA-256. An interrupted download resumes on the next run. `SHA256SUMS.txt` in the release checks
the release files themselves (`sha256sum -c SHA256SUMS.txt`).

One script sets everything up on the first run (Python environment, packages, models) and then
starts the captioning service and the caption bar. Later runs just launch.

**System check.** Before installing anything, the script checks the system and stops with a clear
message if something would not work. It checks:
- the operating system version;
- Python;
- processor and memory;
- disk space;
- the internet connection;
- audio capture;
- the NVIDIA GPU and its driver.

After setup it checks the installed packages, the GPU runtime (it starts a real GPU session), the
models, the configuration and the service port. Run the check any time with `lcf-doctor`
(`.venv/bin/lcf-doctor`, Windows `.venv\Scripts\lcf-doctor.exe`; `--verify-models` also checks every
model checksum, `--json` for scripts). Skip it with `--skip-checks` (Windows `-SkipChecks`).

| | |
|---|---|
| Linux / macOS | `./start.sh` |
| Windows | double-click `start.bat` (or run `.\start.bat` in a terminal) |

It needs Python 3.11 to 3.14 (or [uv](https://docs.astral.sh/uv/)). It runs on the CPU unless the
CUDA build of sherpa-onnx is installed (see the GPU setup below). Close the caption bar to stop everything. Options:
`--cpu` / `--gpu`, `--setup-only`, `--no-overlay`, and `-- <lcf-daemon args>` (Windows: `-Cpu`,
`-Gpu`, `-SetupOnly`, `-NoOverlay`, `-DaemonArgs "--mic"`). The service log goes to `logs/daemon.log`.
On macOS, allow **Screen & System Audio Recording** for your terminal the first time
(*System Settings → Privacy & Security*), then run the script again.

Click **Choose what to caption** on the bar, pick the app that is playing audio — done.

If you prefer doing it by hand (any OS, CPU):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[overlay]"
lcf-models fetch --cpu-only   # resumable, checksummed; lcf-models verify checks them later
lcf-doctor              # system check
lcf-daemon --cpu        # terminal 1: the captioning service (keeps the models loaded)
lcf-overlay             # terminal 2: the floating caption bar
```

### Setup with an NVIDIA GPU (Linux)

```bash
# 1. Create the environment (uv: https://docs.astral.sh/uv/)
uv venv --python 3.11 .venv-lcf
uv pip install --python .venv-lcf -e . \
  "sherpa-onnx==2.0.3+cuda13.cudnn9.onnxruntime1.28.2" \
  -f https://k2-fsa.github.io/sherpa/onnx/cuda.html
# CUDA 13 + cuDNN 9 runtime libraries (skip if you already have a CUDA 13 PyTorch env to point at)
uv pip install --python .venv-lcf "nvidia-cuda-runtime>=13,<14" "nvidia-cublas>=13,<14" \
  "nvidia-cuda-nvrtc>=13,<14" "nvidia-nvjitlink>=13,<14" "nvidia-cufft>=12,<13" \
  "nvidia-curand>=10.4,<11" "nvidia-cudnn-cu13>=9,<10"

# 2. Download the models (once; everything runs offline afterwards)
.venv-lcf/bin/lcf-models fetch          # ~2 GB, or `fetch --cpu-only` for ~1.1 GB

# 3. Caption bar dependency (system Python)
sudo pacman -S pyside6                  # Debian/Ubuntu: sudo apt install python3-pyside6.qtwidgets
                                        # Fedora: sudo dnf install python3-pyside6
```

Point the engine at the CUDA libraries you installed (see [Configuration](#configuration)), then:

```bash
source .venv-lcf/bin/activate
lcf-daemon          # terminal 1: the captioning service (keeps the models loaded)
lcf-overlay         # terminal 2: the floating caption bar
```

After this, `./start.sh` uses `.venv-lcf` and runs on the GPU automatically.

## Usage

### The caption bar

| Action | How |
|---|---|
| Choose what to caption | click **•••** on the bar (or the bar itself when nothing is attached) |
| Caption yourself as "You" | **•••** → *My microphone* → pick a microphone |
| Name a speaker | click their label (e.g. *Speaker 2*) → type a name; recognised next time too |
| Search what was said | **•••** → *Transcript…* (or the transcript shortcut below) |
| Names, products, jargon | **•••** → *Custom words…* (one per line) |
| Language | **•••** → *Language* → pick one (downloads once if needed; loads in a few seconds while the current language keeps captioning) |
| Move the bar | drag the **dots** on its left edge, anywhere on the screen · double-click them to reset |
| Move the bar with the video window (KDE) | **•••** → *Follow the video window* |
| Pause / stop | **•••** → *Pause* / *Stop captioning* |
| Text size | **•••** → *Text size* |
| Save the transcript | **•••** → *Save transcript* → Markdown / SRT / WebVTT |
| Hide / show | **•••** → *Hide captions*, the tray icon, or the show / hide shortcut below |

Everything except the dots and the **•••** button is click-through, so the bar never blocks the
video controls under it. The bar is a free-floating window: it stays where you put it, and it can
go anywhere on the screen, inside or outside the video's window. On KDE you can turn on **•••** →
*Follow the video window*: the bar then moves with the captioned app's window when it moves,
resizes or goes fullscreen, keeping the offset you dragged it to (and it can still be placed outside
that window). When nobody is speaking (or the video is paused) it shrinks to a small pill.

### Global shortcuts

| Action | KDE (Linux) | Windows |
|---|---|---|
| show / hide captions | **Meta+Ctrl+C** | **Ctrl+Alt+C** |
| pause / resume | **Meta+Ctrl+P** | **Ctrl+Alt+P** |
| unlock the bar to move / resize it | **Meta+Ctrl+U** | **Ctrl+Alt+U** |
| transcript panel | **Meta+Ctrl+T** | **Ctrl+Alt+T** |

- **KDE**: run `lcf-ctl install-shortcuts` once; change them in *System Settings → Keyboard →
  Shortcuts* (search "Live captions").
- **Windows**: active while the caption bar runs, nothing to install.
- **macOS** and other Linux desktops: use the bar's **•••** menu, or bind `lcf-ctl overlay toggle`
  (etc.) to keys in your system's shortcut settings.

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
- an unknown voice stays "Speaker N": recognition is deliberately conservative;
- a name is checked against every new fingerprint while it is shown. If the voice no longer
  matches, the name is taken off from that point on;
- a name only changes lines from the moment it was given or recognised. Earlier lines keep the
  label they had, in the bar, the transcript panel and exported files.

When the speaker model can't keep up (see *When the CPU can't keep up* below), saved names are
switched off until it can.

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

Sessions are stored in `sessions.db` (SQLite) in the data folder — see [Where files go](#where-files-go).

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
| Firefox, LibreWolf, FireDragon | `about:debugging` → *This Firefox* → *Load Temporary Add-on…* → `extension/dist/firefox/manifest.json` | Linux: the tab's own PipeWire stream · Windows / macOS: the whole browser's audio (Firefox has no tab-capture API) |
| Chrome / Chromium / Edge | `chrome://extensions` → *Developer mode* → *Load unpacked* → `extension/dist/chrome` | `tabCapture`: just that tab, which stays audible (all systems) |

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

### Caption languages: keep models loaded or not

Switching language loads the new speech model in the background (about 1–4 s); captions continue in
the current language until it is ready, then switch from the next sentence. Whether models of
languages you used before stay in memory is your choice:

```toml
[runtime]
keep_language_models = true   # true (default): switching back to a language used before is instant
                              # false: only the language in use is loaded — least memory, but every
                              #        switch loads the model again
max_language_models = 2       # with true: at most this many models loaded at once (the oldest is freed)
preload_languages = []        # e.g. ["de", "es"]: loaded at start, kept, so even the first switch is instant
```

| Setting | Memory | Switching |
|---|---|---|
| `keep_language_models = false` | one model | every switch loads (~1–4 s) |
| `keep_language_models = true` (default) | up to `max_language_models` models | back to a recent language: instant |
| `preload_languages = [...]` | those models too, from the start | to those languages: always instant |

Measured switch times (RTX 3050 Laptop, GPU path; captions keep running in the old language while loading):

| Switch | `keep_language_models = true` (default) | `keep_language_models = false` / `--unload-languages` |
|---|---|---|
| English → German, first time | 2.4 s, in the background | 2.4 s, then English is freed |
| back to English | instant | 1.2 s (reloads) |
| back to German | instant | reloads again |
| to a language in `preload_languages` | instant | instant |

With the default `max_language_models = 2`, loading a third language (Spanish: 3.6 s) frees the least
recently used one. On a busy machine (e.g. while screen recording) first loads took up to 6 s.

A model takes about 0.1–0.3 GB (other languages) or 1.2 GB (English, GPU memory on the GPU path).
When English runs on the GPU, the other languages' (small) models run on the CPU.
For a single run, `lcf-daemon --unload-languages` is the same as `keep_language_models = false`
(with the start scripts: `./start.sh -- --unload-languages`, `start.bat -DaemonArgs "--unload-languages"`).

### Which model runs where: device profiles

`[runtime] profile` (or `lcf-daemon --profile …`). `auto`, the default, picks the first one that fits
in the GPU memory that is free when the service starts:

| Profile | Speech model | Speaker model | GPU memory | Speaker-labelled line (p95) |
|---|---|---|---|---|
| `gpu` | GPU | GPU | 2.0 GB | 1.48 s |
| `gpu-lite` | GPU | CPU (4 threads) | 1.5 GB | 2.45 s |
| `cpu` | CPU | CPU | 0 | needs a fast multi-core CPU |

Measured on the full AMI meeting ES2004a in real time (RTX 3050 Laptop, i5-13420H): speaker accuracy
99.0 % (`gpu`) and 99.2 % (`gpu-lite`), 0 words from silence and music in both. The speaker model is
not cheap on a laptop CPU (~0.45 s per 0.48 s of audio), so `gpu-lite` waits longer for it
(`[fusion] max_wait_ms` 2500) instead of guessing speakers; that is where the later labels come from.

#### When the CPU can't keep up (`gpu-lite` / `cpu` on a slow or battery-powered CPU)

The speaker model has to process each 0.48 s of audio in under 0.48 s. On a weaker CPU, or on
battery (where the power manager lowers the clock), it can fall behind. Captions are never delayed
by this; only the speaker labels are. This is what happens:

1. **Pinned to the fast cores.** On hybrid Intel CPUs (Linux) the speaker model runs on the
   performance cores, on mains and on battery. ONNX Runtime's busy-waiting ("spinning") is used
   only on mains power. `[diar] pin_cores`, `[diar] allow_spinning`.
2. **No guessing while behind.** A word is labelled only once the speaker model has covered it.
   While the model is behind, a word that waits longer than the limit gets an unknown speaker
   (`SPEAKER_??`) instead of a guess. Around a skip (next step), a word is labelled only when real
   evidence covers it.
3. **Skip-ahead.** If labels fall more than `[diar] max_backlog_s` (10 s) behind, the speaker model
   skips to recent audio, keeping the last 5 s. Words in the skipped audio are shown as
   `SPEAKER_??`. No audio or captions are lost; only those words go without a speaker.

   The speaker model keeps its label numbers across a skip-ahead. Because a label that comes back
   after a skip could belong to someone else, names are switched off while this happens (next step).
4. **Limited labels mode** (`degraded_diarization` in the status). From the first skip-ahead:
   - saved names are switched off for new lines. Lines already shown keep their names;
   - a label that comes back after a skip is never assumed to be the same person (and so never
     gets that person's name) just because the speaker model reused the label;
   - a notice says so, and offers to switch speaker labels to the GPU (one click) or suggests
     plugging in.
5. **Leaving limited labels mode.** All of these must hold:
   - no skip-ahead for 60 s;
   - labels less than 2.5 s behind, continuously, for 30 s;

   Then, for each speaker, a saved name comes back only if:
   - at least 10 s of that speaker's speech has been heard since the last skip;
   - at least 2 separate voice fingerprints from that speech match the same saved person;
   - the normal confidence threshold and the margin over the second-best match both pass.

`[diar] safeguard = "off"` turns steps 3–5 off: labels then fall behind without limit.

**What it looks like on the test laptop** (i5-13420H, battery, turbo off, ES2004a meeting in real
time):
- the speaker model runs at about 0.65 s per 0.48 s of audio;
- it skips ahead about every 20 s (52 times in 17.5 min, about 4.5 s each);
- about a quarter of the words show `SPEAKER_??`, no names are shown, and no words are lost;
- labelled words were 98.5 % correct (99.0–99.3 % in earlier battery runs that skipped less often);
- no wrong names, no strangers named, no guessed speakers.

Not yet re-measured with the current settings: battery with turbo on, and unplugging then plugging
back in mid-meeting. An earlier run of that case (with 1 s kept at each skip) mixed up two of the
four speakers for part of the meeting and showed one wrong name.

Plug in, or use the `gpu` profile, for full labels and names.

When limited labels mode ends, the speaker model restarts once (no audio skipped) and continues with
new label numbers (5–8). From then on labels are stable again, and names come back under the rule
above.

| Section | What it controls |
|---|---|
| `[runtime]` | device profile, language, keeping / preloading language models, model folder, CUDA library folders, VRAM limit |
| `[audio]` | buffering and clock-drift correction |
| `[vad]` | voice detection thresholds, pre-roll, hangover |
| `[asr]` | speech model device, runner (`engine`), chunk size, threads |
| `[diar]` | speaker model device and streaming profile |
| `[fusion]` | how long to wait for speaker evidence, anti-flicker, line breaks |
| `[server]` | daemon port, allowed browser origins, session database |

The caption bar remembers its own position and text size in `overlay.json` in the config folder.

### Where files go

| | Linux | Windows | macOS |
|---|---|---|---|
| Models | `~/.cache/lcf/models` | `%LOCALAPPDATA%\lcf\cache\models` | `~/Library/Caches/lcf/models` |
| Settings (bar, language, custom words) | `~/.config/lcf` | `%APPDATA%\lcf` | `~/Library/Application Support/lcf` |
| Transcripts and saved voices (`sessions.db`) | `~/.local/share/lcf` | `%APPDATA%\lcf` | `~/Library/Application Support/lcf` |

Set `LCF_MODELS_DIR` to keep the models somewhere else.

## Performance

Measured on an RTX 3050 Laptop (6 GB) unless noted; how each number is produced is in
[`docs/results.md`](docs/results.md), and every one comes from a script in `lcf/bench/` that can be re-run.

**Speed and resources**

| | Result | Target |
|---|---|---|
| "Speaking…" marker after speech starts (p95) | 0.46 s | ≤ 0.5 s |
| First live words after a turn starts | median 0.95 s, p95 1.58 s | — |
| Speaker-labelled caption after a word ends (p95) | 1.48 s GPU · 2.45 s `gpu-lite` · 1.64 s CPU (16-core Xeon) | ≤ 1.8 s |
| Engine lag during a 20-minute live session (p95) | 105 ms | < 300 ms |
| Peak GPU memory (speech + speaker models) | **2.0 GB** (1.5 GB `gpu-lite`; 2.9 GB before 2026-12-05) | ≤ 4.2 GB |
| Switching to another feed | 0.04 s | < 1 s |

**Accuracy**

| | Result | Notes |
|---|---|---|
| Word error rate, LibriSpeech test-clean / test-other | **2.62 %** / **5.92 %** | public test sets; streaming 160 ms chunks, CPU INT8 model, Whisper normaliser ([benchmark workflow](.github/workflows/benchmark.yml)) |
| Words given the right speaker — AMI meetings, 16 test meetings | 93.7 % | 4 speakers each; ≥ 85 % target |
| Captions produced from 6 min of silence and music | 0 words | no hallucinated text |
| Named people recognised in later meetings (AMI) | 5 of 7, **0 wrong names**, 0 of 8 strangers named | median 5.4 s of clean speech before the name appears |
| Echo guard (mic without headphones, simulated room echo) | 100 % of echo muted after the first second · 0 % of non-echo speech muted · 12–16 % of your frames muted while talking over the call | |

On a 4-vCPU cloud machine (GitHub Actions) the English model decoded at 0.8–0.9× real time, i.e.
too slow for live captions: the CPU path needs a fast CPU with more cores (it keeps up on a 16-core
Xeon), otherwise use the GPU or `--no-diar`.

Known limits: up to **4 simultaneous speakers**; two very similar voices are sometimes confused
(2 of 16 test meetings scored ~72 %); speaker labels restart when you switch feeds (named voices
are recognised again); the numbers above are for English — other languages use smaller models.

## Troubleshooting

Start with **`lcf-doctor`**: it checks the system, the packages, the GPU runtime and the models, and
says how to fix each problem. If models are damaged, `lcf-models verify` names the bad files and
`lcf-models fetch` downloads them again.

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

Linux: always-on-top over fullscreen needs a compositor with the layer-shell protocol (KDE Plasma,
Sway, Hyprland…). Windows: games and players in *exclusive* fullscreen draw over every window; use
borderless / windowed fullscreen. Anywhere: the browser extension's in-page captions stay visible
in fullscreen web video.
</details>

<details>
<summary><b>macOS: no apps in the list, or no sound captured</b></summary>

Allow your terminal (or Python) under *System Settings → Privacy & Security → Screen & System Audio
Recording* (called *Screen Recording* before macOS 15), quit the terminal completely and start again. Capture needs macOS 13 or newer.
</details>

<details>
<summary><b>Windows: the app is not in the list</b></summary>

Only apps that have opened an audio session appear: start playing something first. Per-app capture
needs Windows 11 (Windows 10 only from build 20348; regular Windows 10 21H2/22H2 builds are older). If `start.bat` closes immediately, run it
from a terminal to read the error; Python 3.11 to 3.14 (64-bit) must be installed (`winget install
Python.Python.3.12`).
</details>

<details>
<summary><b>Captions lag behind on the CPU</b></summary>

The CPU path needs a fast multi-core CPU. Close heavy programs, or run with `--no-diar` (no speaker
labels) via `./start.sh -- --no-diar` / `start.bat -DaemonArgs "--no-diar"`.
</details>

## How it works

```
 app / tab / stream / file / mic
        │  (per-app capture: PipeWire / WASAPI / ScreenCaptureKit; ffmpeg; browser extension)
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

1. **Capture** — audio from one application only (PipeWire on Linux, WASAPI process loopback on
   Windows, ScreenCaptureKit on macOS), a stream, a file, or the browser; the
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
What is borrowed and what is built: [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Privacy

- All processing is local. The service listens on `127.0.0.1` only.
- Web pages cannot connect to it: only this project's extensions and local programs are accepted.
- Transcripts and saved voices are stored only in `sessions.db` ([Where files go](#where-files-go));
  delete the file to remove them.
- Nothing is uploaded, and there is no telemetry.

## Development

```bash
uv pip install --python .venv-lcf -e ".[dev]"
.venv-lcf/bin/python -m pytest                 # unit, integration and smoke tests
LCF_SMOKE=1 .venv-lcf/bin/python -m pytest tests/test_smoke.py   # real models on the CPU
```

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on Linux, Windows and
macOS with Python 3.11 to 3.14: unit tests and the caption bar (offscreen Qt), a smoke test that
captions a recording with the real models and drives a real `lcf-daemon`, the start scripts from a
clean checkout, and the browser extension build.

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
lcf/sources/   capture: file replay, ffmpeg streams, PipeWire per-app + mic, browser audio,
               helpers/ for Windows (WASAPI) and macOS (ScreenCaptureKit) + mic (PortAudio)
lcf/platform.py  per-OS folders, process checks, ffmpeg
lcf/vad/       Silero voice gate
lcf/asr/       streaming speech-to-text adapters (one per model family)
lcf/diar/      streaming Sortformer (+ worker process on the GPU)
lcf/fusion/    word ↔ speaker alignment, anti-flicker, tentative / commit / relabel
lcf/server/    lcf-daemon: WebSocket service, feed switching, port discovery
lcf/overlay/   caption bar (PySide6; Wayland layer-shell, optional window following, Windows / macOS click-through)
lcf/sinks/     terminal view, JSONL log, SQLite sessions
lcf/export.py  Markdown / SRT / VTT export
lcf/bench/     metrics and benchmark gates
extension/     browser extension (Firefox family + Chrome)
start.sh, start.bat   one-command setup + launch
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
- [x] Windows and macOS (per-app capture, caption bar, CI on all three), one-command start scripts
- [ ] Windows / macOS: GPU acceleration, KDE-style docking to the captioned window
- [ ] One multilingual model with automatic language detection (NVIDIA Nemotron 3.5, 40 locales)
- [ ] Hindi and other Indian languages
- [ ] Custom vocabulary for languages other than English

## Acknowledgements

Built on [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx),
[ONNX Runtime](https://onnxruntime.ai), NVIDIA's
[Nemotron Speech Streaming](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) and
[Streaming Sortformer](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) models,
[Silero VAD](https://github.com/snakers4/silero-vad), NeMo TitaNet (voice fingerprints), the
sherpa-onnx streaming Zipformer models (other languages), PipeWire, comtypes / pycaw, PyObjC,
PortAudio (sounddevice), and Qt / PySide6. Accuracy is
measured on the [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/).

## License

The code is released under the [MIT License](LICENSE). The speech, speaker and voice-detection
models are not part of this repository: they are downloaded from their authors and come with their
own licenses — see each model's page before redistributing them.
