# ADR 0001 — Engine architecture for Live-Captions-Free (Milestones 1–2)

Status: accepted (2026-11-30) · Scope: capture, VAD, streaming ASR, streaming diarization, fusion, CLI

## Context
Real-time, fully local, speaker-attributed captions on a Linux laptop (RTX 3050 6 GB, KDE Wayland,
PipeWire 1.6). Budget: ≤ 4.2 GB VRAM for us, tentative text ≤ 0.5 s, speaker-labelled text ≤ 1.8 s.
English first; other languages must be a config change plus at most one adapter class.

## Decisions

### 1. One inference runtime: ONNX Runtime (no PyTorch / NeMo at run time)
*Planned:* NeMo + PyTorch for both GPU models.
*Changed because:* a dry run showed NeMo would downgrade 5 packages (`packaging`, `omegaconf`,
`fsspec`, `ml-dtypes`, `urllib3`) in the shared Diffusion venv, and a separate PyTorch+CUDA venv
costs ~5 GB on a disk with 13 GB free. ONNX exports of both models exist, so we use:

| Job | Model | Runtime | Device | Measured |
|---|---|---|---|---|
| Speech-to-text | `nvidia/nemotron-speech-streaming-en-0.6b`, 160 ms chunks (sherpa-onnx export) | sherpa-onnx 2.0.3 (bundled ORT 1.28, CUDA 13 build) | GPU fp16 (our conversion) / CPU int8 | see `docs/results.md` |
| Who-spoke-when | `nvidia/diar_streaming_sortformer_4spk-v2.1` (ONNX export) | onnxruntime-gpu 1.32 | GPU | ~620 MB, 90–110 ms per 0.48 s step on a shared GPU |
| Voice gate | Silero VAD | onnxruntime (CPU EP) | CPU | 0.17 ms per 32 ms frame, 0 VRAM |

* ~~Both GPU users live in one process and share one CUDA context.~~ **Revised 2026-12-01:** the
  first run with *both* models on the GPU crashed: sherpa-onnx bundles its own ONNX Runtime and
  the diarizer uses the `onnxruntime-gpu` wheel, and two ORT CUDA providers in one process crash
  whichever loads second (segfault / abseil "Hash table size overflow"). Earlier laptop runs never
  hit this because the GPU was busy and the speech model ran on the CPU. The diarizer now runs in
  its **own worker process** (`lcf/diar/worker.py`, `[diar] process = "auto"`: separate when on
  CUDA), behind the same interface; frames are bit-identical (test). Cost: a second CUDA context;
  measured total for both processes is in `docs/results.md`. Benefit: a diarizer crash no longer
  takes the captions down.
* CUDA 13 + cuDNN 9 libraries are borrowed from the existing PyTorch venv by `dlopen` at start-up
  (`lcf/cuda_libs.py`, `runtime.cuda_lib_dirs`), so nothing is installed twice.
* Separate venv `.venv-lcf` (~200 MB + sherpa/ORT wheels) keeps the Diffusion venv untouched.

### 2. FP16 ASR made locally
The published GPU-capable export is fp32 (2.4 GB of weights). INT8 does not run on the CUDA EP
(int8 matmuls fall back to CPU: RTF ≈ 0.9). `lcf/tools/fp16.py` converts to fp16 (1.2 GB), with two
fixes for >2 GB graphs (shape inference from disk; internal mask Casts retargeted to fp16).

### 3. Streaming Sortformer state machine in NumPy
The ONNX graph is a single step; FIFO, speaker cache and "keep the most informative frames"
compression are ported from NeMo (via the parakeet-rs v2 reference) in `lcf/diar/sortformer.py`.
Features are computed incrementally with true left context (no chunk-edge artefacts).
Profile: NVIDIA's low-latency v2.1 settings — chunk 6, right context 7, FIFO 188, cache 188,
update 144 (frames of 80 ms) → 1.04 s look-ahead, a step every 0.48 s.

### 4. Process / thread topology
```
ffmpeg | pw-record  (child process per feed: a stuck device can't freeze the engine)
(diarizer model itself runs in a worker process when on the GPU; see decision 1)
   │ raw f32 16 kHz mono
reader thread ── stamps time.monotonic_ns() ──▶ RingBuffer (30 s, drop-oldest) + StreamTimeline
                                                   │                    │
                                  ASR thread: VAD gate → recognizer    diarizer thread: all audio
                                                   └──────── bounded queue ───────┘
                                                        main thread: Fusion → sinks
```
The overlay UI (Milestone 3) will be a separate process subscribing over WebSocket, so an engine
stall can never freeze the overlay.

### 5. Time
`SessionClock` = monotonic seconds since engine start. Each stream maps sample index → session time
by sample count, re-anchored when the arrival clock disagrees by > 20 ms (min-error over a 5 s
window, since arrivals are only ever late) or when a > 0.25 s jump persists 0.5 s (source paused).

### 6. Fusion (two-pass)
Pass 1: ASR partials → `Tentative` immediately (only the not-yet-committed tail).
Pass 2: a stable word waits until diarization covers `t1 + 0.3 s` (max 1.5 s, then best guess),
gets the speaker with the largest time-weighted probability, passes a 400 ms anti-flicker filter,
and is appended to the current line → `Commit` (upsert by `seg_id`). Guessed lines are re-checked
when the diarizer catches up → `Relabel`. Microphone words skip all of this → `You`.

### 7. Event schema `lcf.v1` (`lcf/events.py`, JSON Schema via `python -m lcf.events`)
`Activity{stream_id, utt_id, state: start|end, t_speech, speaker_hint}` (voice detected → UIs show
a "speaking…" marker until words arrive; `speaker_hint` only for the mic = "You") ·
`Tentative{stream_id, utt_id, text, words[]}` · `Commit{seg_id, speaker, speaker_conf, text,
words[], t0, t1}` (upsert: same seg_id re-sent with more words; committed words never change) ·
`Relabel{seg_ids[], old_speaker, new_speaker}` · `Status{feed, state, lag_ms, vram_mb, rss_mb,
dropped_blocks, detail{}}`. All carry `schema`, `seq`, `t_emit` (session s). Unknown fields ignored.

### 8. Languages
`config/models.toml` maps `runtime.language` → engine + model dirs. A new language = a new entry
(e.g. a multilingual Nemotron/Parakeet export through the same `sherpa_transducer` adapter) or one
new adapter implementing `StreamingASREngine`. Text post-processing stays inside adapters.

### 9. No training
Pretrained models only (the spec forbids training; the available GPU cluster is reserved for a
targeted fine-tune *only if* gates fail on a specific domain, decided with the user).

### 10. First-caption target: "speaking…" marker (decided with the user, 2026-11-30)
Measured model-only, the streaming ASR shows a turn's first word ~0.6 s (median) after speech
starts: it skips quiet openings ("mm", "uh") and needs most of a word before emitting it. The 80 ms
chunk export does not improve turn starts (0.62 s) and doubles compute. So the ≤ 0.5 s target is met
with an `Activity` marker at voice onset; time-to-first-*words* is still reported (info row in
Gate 2) so the real word latency is never hidden.

## Consequences / risks
* Sortformer is capped at 4 speakers; > 4 needs a clustering diarizer behind the same interface.
* The fp16 conversion is ours, not upstream; accuracy vs fp32 is checked by the Gate 2 run.
* Borrowing CUDA libs from another venv couples us to its CUDA major version (13); if that venv
  changes, point `runtime.cuda_lib_dirs` elsewhere or `pip install nvidia-*-cu13` into `.venv-lcf`.
