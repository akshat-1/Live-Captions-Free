"""Pause-heavy test clip for Milestone G2b (deterministic).

Takes a 10-minute ES2004a excerpt and inserts pauses of 2-8 s at turn boundaries (a gap in the
reference where nobody talks, ideally with a different speaker after it), about one every 20 s.
The pauses are filled with the meeting's own room tone (non-speech stretches of the same
recording), not digital silence, so the voice detector sees what it sees in a real call.

Writes testdata/pauses_es2004a.wav, .rttm (shifted reference) and .json (pause positions, speech
density). Same output for the same seed.

  python scripts/make_pause_clip.py [--start 300 --duration 600 --seed 7]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from lcf.bench import metrics as M  # noqa: E402

SR = 16000


def union(turns):
    segs = sorted((t.t0, t.t1) for t in turns)
    out: list[list[float]] = []
    for a, b in segs:
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def speaker_at(turns, t):
    s = [x.speaker for x in turns if x.t0 <= t < x.t1]
    return s[0] if len(s) == 1 else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", default=str(ROOT / "testdata/ES2004a.Mix-Headset.wav"))
    ap.add_argument("--rttm", default=str(ROOT / "testdata/ES2004a.rttm"))
    ap.add_argument("--start", type=float, default=300.0)
    ap.add_argument("--duration", type=float, default=600.0)
    ap.add_argument("--every", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "testdata/pauses_es2004a"))
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    audio, sr = sf.read(a.wav, dtype="float32")
    assert sr == SR
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    turns = M.read_rttm(a.rttm)
    sp = union(turns)

    # room tone: every non-speech stretch >= 0.5 s of the whole meeting (trimmed 0.1 s each side)
    tone = [audio[int((x[1] + 0.1) * SR):int((y[0] - 0.1) * SR)] for x, y in zip(sp, sp[1:])
            if y[0] - x[1] >= 0.5]
    tone = np.concatenate(tone) if tone else np.zeros(SR, np.float32)

    lo, hi = a.start, a.start + a.duration
    # candidate cut points: the middle of each gap inside the excerpt; prefer a speaker change
    cands = []
    for x, y in zip(sp, sp[1:]):
        if lo + 5 < x[1] and y[0] < hi - 5 and y[0] - x[1] >= 0.15:
            before, after = speaker_at(turns, x[1] - 0.05), speaker_at(turns, y[0] + 0.05)
            cands.append(((x[1] + y[0]) / 2, before is not None and after is not None and before != after))
    cuts, last = [], lo
    for t, change in cands:
        if t - last < a.every:
            continue
        better = [c for c in cands if t <= c[0] < t + 5 and c[1]]   # a speaker change within 5 s
        pick = better[0][0] if better and not change else t
        cuts.append(pick)
        last = pick
    lengths = rng.uniform(2.0, 8.0, size=len(cuts))

    pieces, pauses, shift, cur, tpos = [], [], 0.0, lo, 0
    for cut, ln in zip(cuts, lengths):
        pieces.append(audio[int(cur * SR):int(cut * SR)])
        n = int(ln * SR)
        off = int(rng.integers(0, max(1, tone.shape[0] - n)))
        fill = np.resize(tone[off:off + n], n).astype(np.float32)
        fade = np.linspace(0, 1, 160, dtype=np.float32)               # 10 ms crossfades
        fill[:160] *= fade
        fill[-160:] *= fade[::-1]
        p0 = (cut - lo) + shift
        pauses.append((round(p0, 3), round(p0 + n / SR, 3)))
        pieces.append(fill)
        shift += n / SR
        cur = cut
    pieces.append(audio[int(cur * SR):int(hi * SR)])
    out = np.concatenate(pieces)

    # shifted reference: excerpt time, plus the inserted pause time before each turn part
    lines = []
    bounds = [(c, sum(lengths[:i + 1])) for i, c in enumerate(cuts)]
    for tr in turns:
        a0, a1 = max(tr.t0, lo), min(tr.t1, hi)
        if a1 <= a0:
            continue
        edges = [a0] + [c for c, _ in bounds if a0 < c < a1] + [a1]
        for s0, s1 in zip(edges, edges[1:]):
            sh = sum(ln for c, ln in zip(cuts, lengths) if c <= s0)
            lines.append(f"SPEAKER pauses 1 {s0 - lo + sh:.3f} {s1 - s0:.3f} <NA> <NA> {tr.speaker} <NA> <NA>")
    Path(a.out + ".rttm").write_text("\n".join(lines) + "\n")
    sf.write(a.out + ".wav", out, SR, subtype="PCM_16")
    spoken = sum(b - a_ for a_, b in union(M.read_rttm(a.out + ".rttm")))
    meta = {"source": Path(a.wav).name, "start": lo, "duration": a.duration, "seed": a.seed,
            "pauses": pauses, "pause_s": round(float(lengths.sum()), 2),
            "total_s": round(out.shape[0] / SR, 2), "speech_density": round(spoken / (out.shape[0] / SR), 3)}
    Path(a.out + ".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "pauses"}), f"{len(pauses)} pauses")


if __name__ == "__main__":
    main()
