"""Model-only latency: how much AUDIO must be heard before a word appears (compute time excluded).

For each ASR variant, stream a meeting excerpt in 20 ms blocks, decode after every block, and record
the audio position at which each word first appears. Then, per reference turn onset (after >= 1 s of
silence), report: first visible word appears at (audio position) - onset.
Usage: python cluster/algo_latency.py WAV RTTM START DURATION
"""
import subprocess
import sys

import numpy as np

from lcf.bench.metrics import read_rttm
from lcf.config import load_settings
from lcf.asr.sherpa_transducer import build_from_settings

wav, rttm, start, dur = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
a = np.frombuffer(subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", str(start), "-t", str(dur),
                                  "-i", wav, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                 capture_output=True, check=True).stdout, dtype="<f4").copy()
turns = [t for t in read_rttm(rttm) if start + 1 <= t.t0 < start + dur]
allturns = read_rttm(rttm)
onsets, last = [], -1e9
for t in allturns:
    if t.t0 - last >= 1.0 and start + 1 <= t.t0 < start + dur:
        onsets.append(t.t0 - start)
    last = max(last, t.t1)

for lang in ("en", "en_80ms"):
    S = load_settings(runtime={"language": lang}, asr={"provider": "cpu", "num_threads": 8})
    try:
        asr = build_from_settings(S)
    except Exception as e:
        print(lang, "skipped:", e)
        continue
    sess = asr.new_session(0.0)
    seen: dict[int, float] = {}       # word index -> audio time (s) when first visible
    words = []
    for i in range(0, len(a), 320):
        sess.accept(a[i:i + 320])
        upd = sess.decode()
        if upd is not None:
            words = upd.words
            for k in range(len(words)):
                seen.setdefault(k, (i + 320) / 16000)
    final = sess.finish().words
    after_start = [seen[k] - w.t0 for k, w in enumerate(final) if k in seen]
    after_end = [seen[k] - w.t1 for k, w in enumerate(final) if k in seen]
    ttft = []
    for on in onsets:
        cand = [seen[k] for k, w in enumerate(final) if k in seen and w.t0 >= on - 0.3]
        cand = [c for c in cand if c >= on]
        if cand:
            ttft.append(min(cand) - on)
    p = lambda v, q: float(np.percentile(v, q)) if v else float("nan")  # noqa: E731
    print(f"{lang:8s} words {len(final):4d} | appears after word start p50 {p(after_start,50):.2f} s"
          f" | after word end p50 {p(after_end,50):.2f} p95 {p(after_end,95):.2f} s"
          f" | first text after turn onset p50 {p(ttft,50):.2f} p95 {p(ttft,95):.2f} s (n={len(ttft)})", flush=True)
