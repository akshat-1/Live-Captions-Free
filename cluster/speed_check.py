"""How fast are the CPU models on this machine? Prints real-time factors (RTF < 1 = faster than live)."""
import sys
import time

import subprocess

import numpy as np

from lcf.config import load_settings

S = load_settings()
wav = sys.argv[1]
secs = 60
# decode with ffmpeg (the soundfile wheel for this old glibc has no bundled libsndfile)
a = np.frombuffer(subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", "240", "-t", str(secs),
                                  "-i", wav, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                                 capture_output=True, check=True).stdout, dtype="<f4").copy()
from lcf.asr.sherpa_transducer import build_from_settings as build_asr  # noqa: E402
from lcf.diar.sortformer import build_from_settings as build_diar  # noqa: E402

for th in (2, 4, 8):
    S.asr.num_threads = th
    asr = build_asr(S)
    s = asr.new_session(0.0)
    t = time.time()
    lat = []
    for i in range(0, len(a), 2560):
        s.accept(a[i:i + 2560]); c = time.time(); s.decode(); lat.append(time.time() - c)
    s.finish()
    el = time.time() - t
    print(f"ASR  threads={th}: RTF {el / secs:.3f}, per-160ms-chunk p50 {np.median(lat)*1000:.0f} ms, max {max(lat)*1000:.0f} ms", flush=True)

for th in (2, 4, 8):
    S.diar.num_threads = th
    d = build_diar(S)
    t = time.time()
    for i in range(0, len(a), 320):
        d.feed(a[i:i + 320])
    el = time.time() - t
    print(f"DIAR threads={th}: RTF {el / secs:.3f}, step p50 {np.median(d.step_ms):.0f} ms, p95 {np.percentile(d.step_ms, 95):.0f} ms (budget 480 ms)", flush=True)
