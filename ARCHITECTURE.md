# Architecture

<!-- DRAFT: the author should rewrite this in their own words and complete the "AI assistance"
section before publishing. Facts and numbers below are checked against the code and docs/results.md. -->

Live Captions Free turns the sound of one application into speaker-labelled captions, on the user's
own machine. This document explains how the pieces fit, why they are shaped this way, and which
parts are other people's work.

Deeper design records: [`docs/adr/0001-architecture.md`](docs/adr/0001-architecture.md) (engine),
[`docs/adr/0002-live-feeds-overlay.md`](docs/adr/0002-live-feeds-overlay.md) (service, overlay,
extension). Measurements: [`docs/results.md`](docs/results.md).

## The pipeline in one picture

```
 capture (child process per feed)            lcf-daemon (one process, models loaded once)
 ───────────────────────────────            ─────────────────────────────────────────────────────
 PipeWire pw-record   (Linux)     ┐         reader thread: timestamps every 20 ms block
 WASAPI loopback      (Windows)   │  f32    → ring buffer (drop-oldest, bounded)
 ScreenCaptureKit     (macOS)     ├──PCM──▶      │                         │
 ffmpeg (files, URLs)             │  16kHz  ASR thread:                diarizer thread:
 browser extension (WebSocket)    ┘         Silero VAD gate            all audio → Sortformer
                                            → Nemotron streaming       (same process; worker process
                                                                       only if sherpa owns CUDA)
                                                 │ words + times           │ who-spoke-when frames
                                                 └──────────┬──────────────┘
                                                    fusion: word ↔ speaker, anti-flicker,
                                                    tentative / commit / relabel
                                                            │
                                     speaker identity (voice fingerprints, names)
                                                            │
                        WebSocket lcf.v1 ──▶ caption bar (separate process), browser extension,
                                            lcf-ctl;  SQLite ──▶ saved transcripts, voices
```

Every arrow is bounded: queues have a maximum size and the audio ring drops its oldest audio when
full, so a two-hour call cannot grow memory and a stuck consumer cannot freeze the producer.

## What is borrowed and what is built

### Borrowed (used as-is, credited in the README)

| Piece | From | Role here |
|---|---|---|
| Speech-to-text model | NVIDIA **Nemotron Speech Streaming 0.6B** (cache-aware FastConformer-RNNT), ONNX export by the sherpa-onnx project | turns audio into words every 160 ms |
| Speaker model | NVIDIA **Streaming Sortformer 4spk v2.1**, ONNX export by a community contributor | who of up to 4 people is talking, every 80 ms |
| Voice detector | **Silero VAD** | keeps silence and music away from the speech model |
| Voice fingerprints | NVIDIA NeMo **TitaNet-small** (ONNX, sherpa-onnx release) | recognises a named person in later sessions |
| Other languages | sherpa-onnx streaming **Zipformer** models | German, Spanish, French, Russian, Korean, Chinese |
| Inference runtimes | **sherpa-onnx**, **ONNX Runtime** | run the models on CPU / CUDA |
| Platform libraries | PipeWire tools, comtypes / pycaw, PyObjC, PortAudio (sounddevice), Qt / PySide6, websockets | OS access and UI |

No model was trained or fine-tuned for this project.

### Built for this project

| Piece | Where | What it does and why it is not trivial |
|---|---|---|
| Per-app capture on three OSes | `lcf/sources/` | PipeWire node discovery and recording; Windows WASAPI *process loopback* through raw COM (activation struct layouts, async activation, format fallback); macOS ScreenCaptureKit audio-only stream; all normalised to one 16 kHz mono float stream with a streaming resampler. Feeds re-attach when the app restarts. |
| Clock and buffering | `lcf/clock.py`, `lcf/ringbuf.py` | Every block gets a monotonic timestamp; drift between the device clock and the system clock is detected and corrected so ASR words and speaker frames line up. |
| Streaming Sortformer driver | `lcf/diar/sortformer.py` | The ONNX export is a single step; the streaming state (FIFO, speaker cache, cache compression) is re-implemented in NumPy following NeMo's algorithm, with incremental feature extraction. |
| GPU speech runner + placement | `lcf/asr/nemo_ort.py`, `lcf/engine.py`, `lcf/diar/worker.py` | A port of sherpa-onnx's NeMo streaming decoding (features, windows, greedy / beam search with hotwords) on our own ONNX Runtime session, so GPU weights are allocated exactly (1.45 GB instead of 2.28 GB) and the diarizer shares the runtime and CUDA context. Device profiles (`gpu`, `gpu-lite`, `cpu`) chosen from free GPU memory. Two ONNX Runtime CUDA builds crash one process, so only one may own CUDA; the diarizer falls back to a worker process when sherpa does. ASR and diarization run *in parallel* threads on the same audio. |
| FP16 model conversion | `lcf/tools/fp16.py` | The GPU needs FP16 (INT8 falls back to CPU on CUDA); converts the 2.4 GB FP32 export with fixes for graphs over 2 GB. |
| Fusion | `lcf/fusion/` | Gives each word the speaker who talked most during it; waits up to 1.5 s for speaker evidence; anti-flicker rule (a mid-sentence switch must hold 400 ms); publishes fast *tentative* text, then *commits*, then rare *relabels*. |
| Speaker identity | `lcf/speakers/` | Click-to-name, voice fingerprints from *clean* (single-speaker) speech only, conservative matching (threshold + margin), drift detection when the diarizer reuses a label for another person, guarded profile updates. Measured: 0 wrong names, 0 strangers named. |
| Echo guard | `lcf/echo.py` | Without headphones the call comes back through the mic; correlates the mic envelope with the remote feed over a 0–400 ms delay, learns the echo gain, and lets double talk through. |
| Daemon and protocol | `lcf/server/`, `lcf/events.py` | One long-running service: feed switching without reloading models (~0.02 s), `lcf.v1` event schema, port discovery, origin checks, SQLite sessions and export (Markdown / SRT / VTT). |
| Caption bar | `lcf/overlay/` | Click-through floating bar: Wayland layer-shell + KWin window docking on Linux, per-pixel click-through emulation on Windows / macOS, global shortcuts, transcript search panel. |
| Browser extension | `extension/` | Firefox and Chrome; tab capture (Chrome) or tab → PipeWire stream matching (Firefox); in-page captions for fullscreen video. |
| Measurement | `lcf/bench/`, `tests/`, `.github/workflows/` | Gates for latency, speaker accuracy, hallucination on silence/music, memory, lag; LibriSpeech WER; CI on Linux, Windows and macOS. |

## Key decisions

1. **One runtime, no PyTorch at run time.** Everything is ONNX, which keeps GPU memory under 3 GB
   (one 6 GB laptop GPU shared with video and calls) and makes the CPU path and Windows / macOS
   possible.
2. **Streaming models only.** Whisper-style models decode 30 s windows; streaming RNNT emits words
   every 160 ms and never rewrites them, which is what makes ~1 s live words possible.
3. **Parallel, not sequential.** Speaker labels arrive about a second after words; fusion waits for
   them per word (bounded), instead of running diarization after transcription.
4. **Separate processes where failure is likely.** Capture tools, the GPU diarizer and the UI are
   separate processes: a stuck audio device or a crashing UI never takes the engine down.
5. **Conservative identity.** A wrong name is worse than no name, so recognition prefers to stay
   "Speaker N" (5 of 7 returning people named, 0 wrong).

## AI assistance

<!-- AUTHOR: write this section yourself. Suggested contents, edit freely: -->

This project was built with an AI coding assistant (Claude Code). How it was used:

- *(author: e.g. which parts you designed, which parts the assistant drafted, how you reviewed)*

What I verified by hand:

- *(author: e.g. live captioning sessions on KDE Wayland, the caption bar over fullscreen video,
  naming speakers in a real call, Windows / macOS runs)*

What is verified automatically: every number in the README and `docs/results.md` comes from a
script in `lcf/bench/` that can be re-run; unit and smoke tests run in CI on Linux, Windows and macOS.
