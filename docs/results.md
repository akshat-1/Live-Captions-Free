# Results — Milestones 1–4 (2026-11-30 … 2026-12-03)

Machine: RTX 3050 Laptop 6 GB, 12 threads, 15 GB RAM, KDE Wayland, PipeWire 1.6.8.
**Context:** the first laptop runs (Gate 1, first Gate 2 table) were made while another PyTorch job used
2.7–3.8 GB of GPU memory; the GPU Gate 2 run (2026-12-01) was made with the GPU otherwise idle.

## Gate 1 — getting audio in reliably ✅ (all checks pass)

10-minute run, two streams at once: a real-time file replay + live capture of a browser (FireDragon).
Report: `reports/gate1-20261130-192922.json`.

| Check | Result | Status |
|---|---|---|
| File replay: lost audio | **0 samples** (600.2 s of audio in 600.1 s) | ✅ |
| Browser capture: lost audio | **0 samples** (602.1 s in 602.1 s) | ✅ |
| Replay timing | rate error 3.7 ppm (0.2 ms/min, limit 5 ms/min); no block late | ✅ |
| Clock stability | replay: residual 2.2 ms, 0 re-anchors · browser: residual 18.8 ms, 2 re-anchors (device clock runs ~88 ppm off the system clock, which re-anchoring corrects), 0 gaps | ✅ |
| Memory flat | 56 → 60 MB over 10 min (+4 MB) | ✅ |
| Only the chosen app is captured | Speech app + notification chimes played into a *silent* temporary sink. Chime in the full mix (control): match 1.00 at 71 % level. Chime in our app capture: 0.6 % level (≈ −41 dB, i.e. noise); the speech matches 99.8 % | ✅ |

(A first 10-minute run failed two checks because of bugs in the *test/pacing code*: the replay clock
started before ffmpeg's first block, and the harness itself buffered audio. Both fixed.)

## Gate 2 — captions with speakers (AMI meeting ES2004a, 17.5 min, 4 speakers)

| Check | Result | Status |
|---|---|---|
| Word → speaker accuracy (words with one reference speaker) | **99.7 %** (1,776 / 1,782) — baselines: always-majority 43.7 %, shuffled 32.5 % | ✅ (≥ 85 %) |
| Words during overlapping speech given to one of the active speakers | 100 % (289 / 289) | info |
| Speakers found | 4 hyp ↔ 4 ref, one-to-one | ✅ |
| 3 min noise + 3 min music | **0 words**, 0 tentative flashes | ✅ |
| Engine memory over 17 min | 2,873 → 2,880 MB (flat; no leak) | ✅ |
| Diarizer speed | 113 ms per 0.48 s step on the shared GPU (≈ 0.24 × real time) | ✅ |
| Diarizer + GPU runtime VRAM | 980 MB | ✅ |

Confusion matrix (rows: our labels, columns: reference):
```
            FEE013  FEE016  MEE014  MEO015
SPEAKER_01     776       3       0       1
SPEAKER_02       0       0       0     161
SPEAKER_03       1     574       0       0
SPEAKER_04       1       0     265       0
```
This run used the INT8 speech model **on the CPU** at max replay speed (the GPU model could not load
next to the other job), so it measures *accuracy*, not *latency*.

## Gate 2 on the laptop GPU (RTX 3050 6 GB, real time) — all checks pass ✅

Full ES2004a (17.5 min) replayed at real-time speed + 3 min noise + 3 min music. Speech model FP16
and diarizer both on the GPU (diarizer in its own worker process — ADR §1). GPU otherwise idle.
Report: `reports/gpu_rt/gate2-20261201-110943.json`.

| Check | Result | Status |
|---|---|---|
| First visual feedback ("speaking…" marker or text), p95 | **0.461 s** (median 0.071 s; 61 turn starts, 20 with the marker already showing, 2 missed) | ✅ (≤ 0.5 s) |
| First *words* after a turn starts (info) | median 0.95 s, p95 1.58 s | info |
| Speaker-labelled line after the word ends, p95 | **1.474 s** (median 1.24 s, 2,163 words) | ✅ (≤ 1.8 s) |
| Silence + music | 0 words | ✅ |
| Word → speaker accuracy | **99.1 %** of 1,837 words | ✅ (≥ 85 %) |
| Engine lag | p95 54 ms, max 124 ms | ✅ (< 300 ms) |
| Peak GPU memory (both processes) | **3,278 MB** (speech 2,308 + diarizer worker 970) | ✅ (≤ 4,200 MB) |
| … after the arena-shrinkage fix (2-min re-run, same checks pass) | **2,942 MB** (diarizer worker 970 → 576 MB) | ✅ |
| Lost audio | 0 blocks | ✅ |
| Diarizer step | p95 67 ms per 0.48 s step | info |
| Peak RAM (both processes) | 2,884 MB | ⚠ above the plan's 1.5 GB target (not a gate) |

RAM is mostly ONNX Runtime host-side buffers for the 0.6 B speech model; trimming it is a Milestone 4
item (e.g. arena settings, or the smaller CPU fallback model).

## Gate 2 on the CPU cluster (real time, no GPU) — all checks pass ✅

The laptop GPU was busy, so the real-time latency runs were done on a cluster CPU node
(Xeon Gold 6248, 16 cores: speech model INT8 on 4 threads, diarizer on 8). The full ES2004a meeting
(17.5 min) was replayed **at real-time speed**, followed by 3 min of noise + 3 min of music.
Report: `~/scratch/lcf_runs/rt_vad30/gate2-20261201-001857.json` (cluster).

| Check | Result | Status |
|---|---|---|
| First visual feedback ("speaking…" marker or text), p95 | **0.461 s** (median 0.062 s; 61 turn starts, 23 with the marker already showing, 2 missed) | ✅ (≤ 0.5 s) |
| First *words* after a turn starts (info, not a gate — see ADR §10) | median 0.96 s, p95 1.97 s | info |
| Speaker-labelled line after the word ends, p95 | **1.637 s** (median 1.52 s, 2,120 words) | ✅ (≤ 1.8 s) |
| Silence + music | 0 words | ✅ |
| Word → speaker accuracy | 98.5 % of 1,811 words | ✅ (≥ 85 %) |
| Engine lag, p95 | 168 ms (max 472 ms) | ✅ (< 300 ms) |

**Voice trigger change.** With the old trigger (speech probability ≥ 0.50), the marker's p95 on a
5-min excerpt was 0.85 s: every slow case was a quiet or distant speaker whose probability stayed
≤ 0.5. Lowered to 0.30 open / 0.20 close (`config/default.toml`). Caveat: the music test clip is
synthetic; if real music or room noise triggers false markers, raise `[vad] threshold_on`.

**Why first words take ~0.9 s.** Measured on the model alone (no engine), the streaming speech
model shows a turn's first word a median 0.60 s after speech starts (160 ms chunks; 0.62 s with
80 ms chunks, which also cannot run in real time on CPU: 8 s lag). It skips quiet openings and
needs most of a word before emitting it. Hence the marker (ADR §10).

## Speaker accuracy on the AMI test set (16 meetings, 4 speakers each)

Every meeting of the standard AMI test set, max-speed replay (accuracy only; trigger 0.50, diarizer
"low latency" profile). Words with exactly one reference speaker, best one-to-one label mapping.

| Meeting | Words scored | Accuracy | | Meeting | Words scored | Accuracy |
|---|---|---|---|---|---|---|
| EN2002a | 3,724 | 97.3 % | | IS1009a | 1,366 | **72.5 %** ❌ |
| EN2002b | 3,229 | 98.3 % | | IS1009b | 4,683 | 98.8 % |
| EN2002c | 6,385 | 88.4 % | | IS1009c | 3,711 | **71.9 %** ❌ |
| EN2002d | 3,962 | 99.1 % | | IS1009d | 3,517 | 93.5 % |
| ES2004a | 1,785 | 99.6 % | | TS3003a | 1,901 | 98.6 % |
| ES2004b | 5,129 | 94.7 % | | TS3003b | 3,812 | 99.6 % |
| ES2004c | 5,251 | 99.6 % | | TS3003c | 3,763 | 86.7 % |
| ES2004d | 3,812 | 95.9 % | | TS3003d | 3,656 | 96.4 % |

**All 16: 93.7 % word-weighted (59,686 words), mean 93.2 %; 14 of 16 meetings ≥ 85 %.**

The two failures share the same four (female) speakers. In IS1009c one speaker is split over three
labels and partly merged with another. Diarizer-only tests on IS1009a show it is not a port bug
(the same model with 10–30 s look-ahead: 94.8–95.5 %) — see the sweep below.

**Bug found and fixed on the way:** an earlier cluster run scored ES2004a at 44.8 % because, in
max-speed replays, fusion "guessed" speakers (2,102 of 2,106 words) instead of waiting for the
slower CPU diarizer. Replays now wait; guessed lines are re-checked for 60 s; reports show a
`guess%` column (≤ 0.1 % above).

### Diarizer memory sweep (diarizer only, 80 ms frames, single-speaker frames)
Same 1.04 s look-ahead (so the same caption latency), different speaker memory. `cluster/diar_profiles.py`.

| Setting (frames of 80 ms) | IS1009a | IS1009c | ES2004b | TS3003a | CPU cost |
|---|---|---|---|---|---|
| **ours**: FIFO 188, cache 188, update 144 | 72.2 % | 79.4 % | 97.1 % | 98.0 % | 1× |
| cache 376 | 90.8 % | 77.7 % | 98.0 % | 96.7 % | ~1.8× |
| FIFO 376 | 91.1 % | 66.9 % | 99.6 % | 98.7 % | ~1.8× |
| update every 48 | 90.7 % | 66.2 % | 93.1 % | 98.5 % | ~1.2× |
| FIFO 376 + cache 376 | **92.9 %** | **94.4 %** | **99.4 %** | 97.9 % | ~2.8× |
| look-ahead 1.52 s (adds ~0.5 s latency) | 79.1 % | 94.9 % | — | 98.3 % | ~1× |

Single changes swing a meeting by ±15 points in either direction, so four meetings are too few to
tune on. "FIFO 376 + cache 376" helped all four, so it was then run on 10 more meetings:

| Meeting | ours | FIFO 376 + cache 376 |
|---|---|---|
| EN2002a | 97.6 % | **78.5 %** ⬇ |
| EN2002b | 98.2 % | 96.8 % |
| EN2002c | 70.9 % | **93.2 %** ⬆ |
| EN2002d | 98.8 % | 98.7 % |
| ES2004a | 98.9 % | 97.6 % |
| ES2004c | 99.5 % | 98.1 % |
| ES2004d | 94.5 % | **86.5 %** ⬇ |
| IS1009b | 98.6 % | 98.4 % |
| IS1009d | 93.1 % | 97.4 % ⬆ |

**Decision: default unchanged.** The bigger memory moves the failures to other meetings instead of
removing them; the streaming diarizer's weakness is confusing two similar voices, and no memory
setting fixes that in general. (Frame-level numbers here differ slightly from the word-level table
above, e.g. EN2002c 70.9 % of frames vs 88.4 % of words.) The real fix is speaker profiles
(Milestone 4: voice embeddings that keep a person's label stable) or, if needed, a fine-tune.

Side finding: on the GPU this setting first appeared to need 3.25 GB. That was the CUDA memory
arena keeping blocks of every tensor shape; releasing the arena after each step (now the default)
fits it in a 768 MB cap and cut our own diarizer from 970 to 576 MB, at the same speed.

## Gate 3 — live feeds, overlay (Milestone 3, 2026-12-01, laptop GPU)

Setup: `lcf-daemon` (GPU) + `lcf-overlay` on KDE Wayland. The live feed was a real desktop player
(mpv, captured per-app through PipeWire = Mode B) playing the 4-speaker meeting ES2004a in a loop
into a silent virtual output (the user's own YouTube tab was paused: digital silence, correctly no
captions). Reports: `reports/gate3-20261201-213322.json`, `reports/gate3-20261201-220610.json`.

| Check | Result | Status |
|---|---|---|
| 20-minute live session | 20.0 min, 245 caption lines with speaker pills on the desktop bar | ✅ |
| Peak GPU memory (daemon + diarizer worker) | **2,944 MB** | ✅ (≤ 4,200 MB) |
| Engine lag | p95 105 ms, max 183 ms | ✅ (< 300 ms) |
| Lost audio | 0 blocks | ✅ |
| RAM after the first minute | no growth (peak 2.65 GB) | ✅ |
| Hot-switching (player → file → player → YouTube tab → player) | **4/4 switches, ≤ 0.04 s** to attached; first words on the new feed median 1.8 s | ✅ (< 1 s) |
| Switch speed, 5 file switches (CPU daemon) | 0.2 s first, ~12 ms after; one diarizer reused | ✅ |
| Readable over fullscreen video | the bar is on the layer-shell *overlay* layer (above fullscreen in KWin); **not verified by screenshot**: KWin screen capture returns a blank image whenever a fullscreen window is up | needs a look by eye |
| Browser extension, in-page captions | built and checked (manifests, file references, JS syntax, tab matching against live PipeWire streams); **not yet run in a browser** | needs the user |
| Multi-speaker call | not run | needs the user |

Bugs found by these runs and fixed: `--app` now also matches the stream title shown by
`lcf-ctl list`; the Gate 3 recorder no longer stalls when a switched-to feed is silent.

## Milestone 4 — names, custom words, echo guard, transcript, languages (2026-12-03, CPU)

### Gate 4a — name speakers once, recognise them after a restart
Enrol: replay AMI ES2004a (17.5 min), name each diarizer label after the person who said most of its
words (what clicking the pills does). Restart. Replay the first 10 min of two later meetings with the
same four people (ES2004b, ES2004c), then two meetings with other people (IS1009a, IS1009b).
Voice model: TitaNet-small (CPU, 39 MB); clean speech only (no overlap).

| Check | Measured | Result |
|---|---|---|
| Returning people recognised | **5 of 7** (ES2004b 2/3, ES2004c 3/4) | ⚠️ |
| Clean speech needed before the name appears | 2.6 – 15.8 s (median 5.4 s); 1 of 7 within 3 s | ⚠️ (target was 3 s) |
| Wrong names | **0** | ✅ |
| Strangers named (2 meetings, 8 people) | **0** | ✅ |

The two misses are diarizer limits, not voice matching:

* **MEO015** never got a diarizer label of their own in the enrolment meeting. Their label also
  carried FEE016 and MEE014, so no clean voice was saved.
* **FEE013 in ES2004b** was split across two labels, and neither had enough clean, single-speaker
  speech in the 10 minutes.

In real use, naming such a person again in a later meeting saves their voice.

Bugs these runs found, all fixed:

* **Names stuck after the diarizer reused a label.** Label 4 was correctly named FEE016, then
  carried MEE014 for 300 words under that name. Now an automatic name drops after two recent
  fingerprints that don't match (about 12 s), and the label is judged again.
* **A mixed label could blur a saved voice.** Naming a second label with an existing name now only
  learns from it if it sounds like that person.
* **Too few frames kept.** The identifier kept only 60 s of diarizer frames. At max replay speed the
  recogniser ran more than 60 s behind, so most speech was thrown away (3 pieces used in 10 min).
  It now keeps 300 s, and lines wait for late frames. This made the run-to-run results stable.
* **Replay ring too short.** The audio ring for replays was raised to 300 s; at max speed the
  speech was gone before it could be fingerprinted.

How much clean speech the voice model needs (TitaNet-small, AMI, pooled clean speech per person):

| Speech pooled | Right | Wrong | Strangers named |
|---|---|---|---|
| 6 s (threshold 0.45) | 100 % | 0 | 0 |
| 3 s (threshold 0.45) | 83 % | — | — |
| 2 s (threshold 0.50, used for the first decision) | 75 % | 0 | — |

### Custom words (hotwords)
Uses beam search with sherpa-onnx hotwords (score 2.0). Only switched on when the word list isn't empty.

| Check | Result |
|---|---|
| Extra compute | about 10 % |
| Normal speech (no list words) | identical text |
| Fixed by the list | "Ramaswamy", "Sortformer", "Nemotron" |
| Still wrong | "Prithvi", heard as "Privy" (the model can't spell it from its pieces) |

### Echo guard (microphone without headphones)
Tested on synthetic speaker-to-mic echo with room reverb, at threshold 0.7.

| Check | Result |
|---|---|
| Echo muted | **100 %** after the first second (it first has to prove the echo is real) |
| Other voices muted (headphones, no echo) | **0 %** |
| You talking over the call (double talk) | 12–16 % of your frames muted |
| Learned echo level | 0.28–0.31 (true value 0.30) |

Cost: a few hundred multiply-adds per 32 ms frame.

### Languages
The language can be switched while the daemon runs, and the choice is remembered.

* **German:** a running daemon switched from English to German and captioned German speech
  correctly.
* **Spanish:** installed through `lcf-ctl lang`.
* **Not done:**
  * multilingual Nemotron 3.5 with automatic language detection (needs a custom decoder);
  * Hindi and other Indian languages (only community models exist so far).

### Transcript panel
Search highlighting, speaker filter, live updates, and back-fill of the whole session on open are
covered by tests. It has not yet been looked at by eye during a real call.

## Word error rate on LibriSpeech (2026-12-03, GitHub Actions, CPU)

Public test sets, so the speech model can be compared with other systems. Run by
`.github/workflows/benchmark.yml` (`python -m lcf.bench.wer`), 8 shards per set, run 47091974614.
Nemotron Speech Streaming 0.6B, INT8, CPU, fed in 160 ms streaming chunks with greedy decoding,
each utterance on its own (no VAD, no speaker model). Text normalised with Whisper's English normaliser.

| Test set | Utterances | Words | WER |
|---|---|---|---|
| LibriSpeech test-clean | 2,620 | 52,829 | **2.62 %** |
| LibriSpeech test-other | 2,939 | 52,664 | **5.92 %** |

70 % of test-clean utterances have no error. The worst ones are rare names and sound-alikes
("Stephanos Dedalos" → "Stefano Stedl", "hedge a fence" → "hedge offence").

Speed on these 4-vCPU runners (4 threads): 0.8× real time on test-clean, 0.9× on test-other, i.e.
slower than live. The CPU path needs more or faster cores than a small cloud VM.

## Not yet measured
* Real-time GPU numbers **while another GPU job is running** (the RTX 3050 was idle for the run above).

## Things learned
* INT8 transducer models don't run on ONNX Runtime's CUDA provider (they fall back to CPU). The GPU
  path needs FP16; `lcf/tools/fp16.py` makes it (1.2 GB instead of 2.4 GB FP32).
* The 0.6 B speech model is too heavy for real-time CPU use on this laptop; a CPU fallback for the
  resource watchdog (Milestone 4) should use a small streaming model (e.g. a 20–100 M Zipformer /
  FastConformer-CTC from sherpa-onnx).
* RAM: the CPU INT8 recogniser costs ~1.3 GB of process memory (ONNX Runtime pre-packs weights).

## Less GPU memory: own speech-model runner and device profiles (2026-12-05, branch `gpu-lite`)

Plan: `Live-Captions-Free-Plan-to-Drastically-Reduce-the-GPU-Requirement.md` (milestones G1, G2).
Checks to repeat on other machines: [`docs/manual/G2-device-profiles.md`](manual/G2-device-profiles.md).
Report files below are local (`reports/` is not committed); re-create them with the commands given.
RTX 3050 Laptop 6 GB, i5-13420H (4 performance + 4 efficiency cores), GPU otherwise idle.

### G1: where the memory goes (`python -m lcf.bench.profile`, `reports/profile.json`)

Each stage alone in its own process, 60 s of ES2004a in live-sized chunks.

| Stage | Peak GPU MB | Peak RAM MB | × real time |
|---|---|---|---|
| speech model, GPU FP16 (sherpa-onnx) | 2,278 | 1,437 | 0.105 |
| speech model, CPU INT8, 2 / 4 threads | 0 | 1,359 / 1,425 | 0.59 / 0.58 |
| speech model, INT8 files on the CUDA provider | 282 | 2,033 | 0.62 (INT8 ops fall back to the CPU) |
| diarizer, GPU | 632 | 1,474 | 0.138 |
| diarizer, CPU, 2 / 4 / 6 threads | 0 | 955 | 0.85 / 0.60 / 0.63 |
| voice detector, CPU | 0 | 81 | 0.003 |
| voice fingerprint, CPU | 0 | 175 | 21 ms per 3 s clip |

**Finding 1.** The FP16 speech model has 1.16 GB of weights but takes 2.2 GB right after loading:
ONNX Runtime's default GPU arena grows in powers of two (1, 2, 4 … 1024 MB regions → 2 GB for
1.16 GB). sherpa-onnx does not expose the arena options. The same encoder in our own session with
`session.use_device_allocator_for_initializers` + `kSameAsRequested`: **2,144 → 1,278 MB** after load.

**Finding 2.** The diarizer is *not* cheap on the CPU (0.6 × real time on 4 threads; 6 threads do
not help on this 4-P-core CPU; a dynamic-INT8 copy was no faster, 0.545 vs 0.561, so it was dropped).

### The new runner (`lcf/asr/nemo_ort.py`)

A port of sherpa-onnx 2.0.3's NeMo streaming path (kaldi-native-fbank features, 25-frame windows
moved by 16, greedy and modified beam search with hotword biasing) on the `onnxruntime-gpu` wheel.
Used for the English model on the GPU (`[asr] engine = "auto"`); the CPU path is unchanged
(sherpa-onnx, INT8). Because the diarizer uses the same runtime, both now share one process and one
CUDA context (before: a worker process, because two ONNX Runtime CUDA builds crash one process).
Other languages (sherpa-onnx) run on the CPU when English holds the GPU; English → German → English
switching was checked in one process.

| Check (GPU, FP16) | sherpa-onnx | new runner |
|---|---|---|
| 60 s of ES2004a, greedy: words and timestamps | 57 | 57, all identical |
| GPU memory | 2,278 MB | **1,454 MB** |
| × real time (60 s clip) | 0.123 | 0.111 |
| LibriSpeech test-clean, 655 utterances (shard 0/4), greedy | 324 errors / 13,352 words (2.43 %) | 327 (2.45 %) |
| … modified beam search | 325 (2.43 %) | 327 (2.45 %) |

(simple normaliser, so not comparable to the 2.62 % above.) The two runners differ in 11 of 655
utterances greedy and 20 with beam search, by a word or a comma: the bundled ONNX Runtime 1.28 and
the wheel's 1.32 compute FP16 slightly differently, which flips close decisions.

### G2: profiles, full ES2004a (17.5 min) in real time + 3 min noise + 3 min music

Reports: `reports/g2/gpu/`, `reports/g2/gpu-lite/` (`lcf-bench asr-diar --asr-device cuda --diar-device cuda|cpu`).

| | before (2026-12-01) | `gpu` | `gpu-lite` (diarizer on CPU) |
|---|---|---|---|
| Peak GPU memory | 3,278 MB (2,942 after the arena fix) | **2,048 MB** | **1,486 MB** |
| Word → speaker accuracy | 99.1 % | 99.0 % | 99.2 % |
| Speaker-labelled line after the word ends, p95 | 1.474 s | 1.480 s | 2.446 s |
| First feedback, p95 | 0.461 s | 0.462 s | 0.462 s |
| Words committed with a guessed speaker | — | 0.1 % | 3.0 % |
| Engine lag p95 / max | 54 / 124 ms | 59 / 107 ms | 67 / 144 ms |
| Silence + music | 0 words | 0 words | 0 words |
| Lost audio | 0 | 0 | 0 |
| Peak RAM | 2,884 MB | 2,964 MB | 2,461 MB |

`gpu-lite` with the normal 1.5 s fusion wait (5-min excerpt): 62 % of words committed with a
guessed speaker and accuracy 94.4 %, because a CPU diarizer step took 0.40 s (p95 0.58 s) per
0.48 s. With `max_wait_ms` 2500 (set automatically when the diarizer is on the CPU): 99.7 % on the
same excerpt, 99.2 % on the full meeting. The cost is ~1 s later speaker labels (p95 2.45 s): it
misses the 1.8 s GPU target and meets the plan's 2.5 s lite-tier target.

Not re-run yet: the 16-meeting AMI set (93.7 %) and the speaker-naming gate (Gate 4a). The diarizer
model, its settings and its runtime are unchanged, so those numbers should not move, but they have
not been measured on this branch.

## G2b: `gpu-lite` on a weak or battery-powered CPU (2026-12-05 … 06, branch `gpu-lite`)

Gate definition and every amendment: [`docs/manual/G2b-gate.md`](manual/G2b-gate.md). Committed
summaries: `reports/g2b/summary.md` (round 1, AC), `reports/g2b/summary-r2.md` (round 2, battery),
`reports/g2b/cut-replay.md` (cut replays), `reports/g2b/batt-turbo-off-a8-partial.json`.

**What ships:**
- the diarizer is pinned to one thread per performance core;
- ONNX Runtime spinning only on mains power;
- no guessed speakers around cuts;
- the safeguard: past 10 s behind, skip ahead keeping 5 s with no restart, then
  `degraded_diarization` (no automatic names, `SPEAKER_??` for unlabelled words, a notice offering
  plug-in or the GPU);
- the strict exit rule, then one restart with fresh labels;
- block-wise label scoring for restarts.

**Battery runs, live, ES2004a in real time** (i5-13420H, turbo as listed):

| run | settings | step p50 / p95 ms | labelled acc. | unlabelled | guessed | wrong names / strangers | lost |
|---|---|---|---|---|---|---|---|
| `batt-turbo-off-a1` | before amendment 4 | 781 / 1027 | 98.90 % | 40.0 % | 4.68 % | 1 / 1 | 0 |
| `batt-turbo-off` | as-is (1 s kept) | 617 / 814 | 99.03 % | 25.8 % | 0 | 0 / 0 | 0 |
| `batt-turbo-on` | as-is, turbo on | 638 / 838 | 99.23 % | 28.0 % | 0 | 0 / 0 | 0 |
| `batt-plugin` | as-is, plugged in at 10 min | 446 / 813 | 94.64 % | 12.7 % | 0.05 % | 1 / 0 | 0 |
| `batt-turbo-off-a8` | **keep5 (shipped)** | n/a (lost) | 98.50 % | 25.6 % | 0 | 0 / 0 | 0 |

**Cut replays at max speed** (`scripts/g2b_cut_replay.py`; block accuracy):
- as-is: 98.42 / 99.18 / 99.31 / 99.21 %;
- keep5: 99.17 / 99.14 / 99.41 / 99.02 %;
- opt2 (restart at every cut): 98.11 / 95.19 / 97.78 / 95.80 %, rejected.

The patterns are, in order, batt-plugin, batt-turbo-off, batt-turbo-on and synthetic. Every row had
0 wrong names and 0 guessed words.

**Open, recorded honestly:**
- **keep5 gave no unlabelled gain live.** The replay predicted 16 % unlabelled; live it was 25.6 %.
  The total skipped is set by how far the CPU falls short; keeping 5 s only makes the cuts smaller
  and more frequent.
- **The `batt-plugin` speaker confusion (MEO015/MEE014) is unexplained.** The fixed replay doesn't
  reproduce it, and it was not re-run under keep5.
- **Two keep5 live runs were skipped:** `batt-turbo-on` and `batt-plugin`.
- **`batt-turbo-off-a8` is partial.** Its step timings, temperatures and battery energy were lost to
  a scorer crash (fixed).
- Not done: OpenVINO experiments, the full 16 AMI meetings and Gate 4a on this branch, and the
  LibriSpeech WER re-check with the new runner. LibriSpeech is kept until that re-check is done.
