# Changelog

## 0.2.3 (2026-12-09)

- Caption bar: it is a free-floating window again. On KDE it used to be tied to the captioned
  app's window: it stayed centred on that window and could only be dragged up and down inside it.
  Now the dots drag it anywhere on the screen, in every direction, and it stays where you put it
  (on X11, Windows and macOS also onto another screen; on Wayland it stays on its screen). Following the app's window is an option (**•••** → *Follow the video
  window*, off by default); while following, the bar keeps the offset you dragged it to and can
  still sit outside that window. Settings saved by older versions no longer turn following on.
- Caption bar: dragging no longer springs back or needs several tries. The drag keeps the point
  you grabbed under the pointer, measured inside the bar (a Wayland layer surface doesn't know
  where it is on the screen, so screen positions didn't follow the bar), and the bar keeps its
  size while you drag even when captions arrive.
- Speaker labels: speakers of different sources never share a label. Every source used to number
  its voices from Speaker 1, so after switching from one video to another the new speakers looked
  like the old ones. Numbers are now handed out once per run of the service and never reused,
  not even when the same app is attached again.
- Source picker: only the source being captioned is ticked. A browser plays all its tabs from one
  process, and every tab of that process used to be ticked. Clicking a ticked source now stops
  captioning it (before, it attached it again and could not be unticked).
- New setting `[fusion] sure_share` (default 0 = off): label a speaker only when sure. Being
  measured against docs/manual/sure-labels-gate.md before it is switched on.
- The overlay tests no longer read or write your real overlay settings.

## 0.2.2 (2026-12-06)

- Python 3.14 is supported (3.11 to 3.14). Python 3.15 and newer are refused with a clear
  message, because ONNX Runtime publishes no packages for them yet.
- Windows audio capture: the packed `WAVEFORMATEX` structure declares its Windows layout, as
  Python 3.14 asks (it would become an error in a later Python).
- `lcf-doctor`: the disk check measures the drive where the environment goes (`LCF_VENV`), not
  always the install folder.
- CI tests Python 3.14 on Linux, Windows and macOS.

## 0.2.1 (2026-12-06)

- Python 3.13 is supported (3.11, 3.12 and 3.13). Before, setup refused 3.13, so the Windows
  build did not start on a computer with only Python 3.13 installed. The start scripts now also
  find `py -3.13` / `python3.13`, and on Windows they skip a 32-bit Python.
- CI tests Python 3.13 on Linux, Windows and macOS.

## 0.2.0 (2026-12-06)

**Install and setup**
- Release downloads for Linux, macOS and Windows, plus the Firefox and Chrome extensions, with
  `SHA256SUMS.txt`. Model weights are not included: setup downloads them.
- `lcf-doctor` system check. It runs before setup (standard library only) and after it, and the
  start scripts run it automatically. It checks:
  - the operating system and its version;
  - Python 3.11 or 3.12, 64-bit;
  - the processor and AVX2;
  - memory;
  - disk space;
  - write access;
  - the internet connection to the download sites;
  - audio capture (PipeWire, WASAPI, ScreenCaptureKit);
  - the NVIDIA GPU, driver and free memory;
  - Python packages;
  - ONNX Runtime, starting a real GPU session;
  - ffmpeg and Qt;
  - models;
  - the configuration and device profile;
  - the service port.

  Each problem comes with how to fix it, and `--json` gives machine-readable output.
- Model downloads are pinned to fixed revisions and checked against their SHA-256. They retry with
  back-off, resume after an interruption, show progress and check disk space before starting.
  `HF_ENDPOINT` points them at a Hugging Face mirror. `lcf-models verify` checks installed models.
- `start.sh` works in virtual environments made by uv, which have no pip.

**Less GPU memory (device profiles)**
- The speech model uses its own ONNX Runtime runner. GPU memory is 2.0 GB with the `gpu` profile and
  1.5 GB with `gpu-lite` (speaker model on the CPU), down from 2.9 GB.

**Weak or battery-powered CPUs (`gpu-lite`)**
- The CPU speaker model is pinned to the performance cores. ONNX Runtime busy-waiting is on only on
  mains power.
- A safeguard for speaker labels that fall behind a live feed:
  - no guessed speakers;
  - past 10 s behind, it skips ahead, keeping 5 s of audio (skipped words show `SPEAKER_??`);
  - a "limited labels" mode with saved names off and a notice offering to plug in or use the GPU;
  - a strict rule for leaving that mode;
  - then a single restart with fresh labels.
- Names are checked while shown, and never rewritten on earlier lines.
- A word whose speaker evidence covers all of it is no longer counted as "guessed" when only the
  short margin after it is still pending. On live feeds the no-guess hold applies from the first
  word.
- Measured results and known limits: `docs/results.md` (G2b) and `docs/manual/G2b-gate.md`.

**Languages**
- Switching languages loads the new model in the background. Used models stay loaded
  (configurable), and preloading is optional.

## 0.1.0 (2026-12-03)

Milestones 1–4 on Linux, Windows and macOS:
- live captions with speaker labels;
- the caption bar and browser extension;
- speaker names;
- custom words;
- the echo guard;
- caption languages;
- the transcript panel.
