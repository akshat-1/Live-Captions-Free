"""Diarizer-only comparison of streaming profiles (frame level, 80 ms frames).
For frames where the reference has exactly one speaker AND the diarizer has exactly one, report
the share attributed correctly under the best one-to-one label mapping; also missed speech.
Usage: [DIAR_SET=sweep|pair] python cluster/diar_profiles.py MEETING [MEETING...]   (files in ~/scratch/lcf_data)"""
import itertools
import os
import subprocess
import sys
import time

import numpy as np

from lcf.config import load_settings
from lcf.diar.sortformer import StreamingSortformer

PROFILES = {   # (chunk_len, right_context, fifo_len, spkcache_len, update_period) — NVIDIA presets
    "very_low_0.32s": (3, 1, 188, 188, 144),
    "low_1.04s (ours)": (6, 7, 188, 188, 144),
    "high_10s": (124, 1, 124, 188, 124),
    "offline_30s": (340, 40, 40, 188, 300),
}
# Same 1.04 s look-ahead as ours, different memory settings (plus one 1.52 s look-ahead reference).
SWEEP = {
    "low (ours)": (6, 7, 188, 188, 144),
    "low cache376": (6, 7, 188, 376, 144),
    "low fifo376": (6, 7, 376, 188, 144),
    "low update48": (6, 7, 188, 188, 48),
    "low c376+f376": (6, 7, 376, 376, 144),
    "rc13_1.52s": (6, 13, 188, 188, 144),
}
PAIR = {k: SWEEP[k] for k in ("low (ours)", "low c376+f376")}
PROFILES = {"sweep": SWEEP, "pair": PAIR}.get(os.environ.get("DIAR_SET", ""), PROFILES)
S = load_settings()
D = os.path.expanduser("~/scratch/lcf_data")
model = str(S.runtime.models_path / S.models["diar"]["sortformer"]["file"])
for m in sys.argv[1:]:
    a = np.frombuffer(subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", f"{D}/{m}.wav", "-ac", "1",
                                      "-ar", "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout,
                      dtype="<f4").copy()
    T = int(len(a) / 16000 / 0.08) + 50
    spk, R = {}, np.zeros((T, 8), bool)
    for line in open(f"{D}/{m}.rttm"):
        f = line.split(); s0, du = float(f[3]), float(f[4])
        k = spk.setdefault(f[7], len(spk)); R[int(s0 / 0.08):int((s0 + du) / 0.08), k] = True
    R = R[:, :len(spk)]
    for name, (c, r, fi, sc, up) in PROFILES.items():
        d = StreamingSortformer(model, "cpu", c, r, fi, sc, up, num_threads=8)
        t = time.time(); fr = []
        for i in range(0, len(a), 16000):
            fr += d.feed(a[i:i + 16000])
        fr += d.flush()
        P = np.concatenate([x.probs for x in fr]); n = min(len(P), len(R)); H = P[:n] > 0.5; RR = R[:n]
        both = (RR.sum(1) == 1) & (H.sum(1) == 1)
        hy, rf = H[both].argmax(1), RR[both].argmax(1)
        best = max(sum(np.sum((hy == h) & (rf == perm[h])) for h in range(H.shape[1]) if h < len(perm))
                   for perm in itertools.permutations(range(RR.shape[1]), min(RR.shape[1], H.shape[1])))
        miss = np.mean(H[RR.any(1)].sum(1) == 0)
        print(f"{m} {name:18s} attribution {100 * best / max(both.sum(), 1):5.1f}%  missed speech {100 * miss:4.1f}%"
              f"  speakers used {(H.sum(0) > 0).sum()}  ({time.time() - t:.0f}s)", flush=True)
