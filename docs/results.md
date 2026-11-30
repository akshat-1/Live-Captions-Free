# Results — Milestones 1–2 (2026-11-30)

Machine: RTX 3050 Laptop 6 GB, 12 threads, 15 GB RAM, KDE Wayland, PipeWire 1.6.8.
**Important context:** during all of these runs another job (a PyTorch "Diffusion" process) was using
2.7–3.8 GB of GPU memory at ~96% GPU utilisation, and the CPU was often loaded. That job was left
alone; it blocked the GPU speech-to-text model from loading (see "Not yet measured").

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

## Not yet measured (blocked by the GPU being busy)
* **First-caption latency (≤ 0.5 s)** and **speaker-labelled latency (≤ 1.8 s)** need a real-time
  replay with the FP16 speech model on the GPU. The CPU path is too slow for real time on this
  laptop (0.73–0.96 s of compute per 1 s of audio at 4 threads, even when the machine is idle).
* **Peak VRAM of the full GPU configuration** (budget 4.2 GB; estimate ≈ 2.5–3 GB).
* Run when the GPU is free:
  ```bash
  lcf-bench asr-diar --clip testdata/ES2004a.Mix-Headset.wav --rttm testdata/ES2004a.rttm \
      --start 240 --duration 300 --silence testdata/silence_music.wav
  ```

## Things learned
* INT8 transducer models don't run on ONNX Runtime's CUDA provider (they fall back to CPU). The GPU
  path needs FP16; `lcf/tools/fp16.py` makes it (1.2 GB instead of 2.4 GB FP32).
* The 0.6 B speech model is too heavy for real-time CPU use on this laptop; a CPU fallback for the
  resource watchdog (Milestone 4) should use a small streaming model (e.g. a 20–100 M Zipformer /
  FastConformer-CTC from sherpa-onnx).
* RAM: the CPU INT8 recogniser costs ~1.3 GB of process memory (ONNX Runtime pre-packs weights).
