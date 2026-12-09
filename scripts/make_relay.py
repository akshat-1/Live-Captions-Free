"""More-than-4-voices test recordings ("relays") for the sure-labels gate.

  python scripts/make_relay.py            # -> ~/.cache/lcf/relay/<A>+<B>.wav / .rttm

Ten minutes of one AMI meeting (from minute 10, or the last 10 minutes of a shorter meeting)
followed by ten minutes of a meeting of another series: 4 new voices arrive after 4 others have
used every speaker number. Deterministic; reference speakers keep their AMI ids (distinct people).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

AMI = Path.home() / ".cache/lcf/ami"
OUT = Path.home() / ".cache/lcf/relay"
PAIRS = {"tune": [("EN2002a", "IS1009a"), ("ES2004a", "TS3003a")],
         "test": [("EN2002c", "IS1009c"), ("ES2004c", "TS3003c")]}
PART_S, FROM_S, SR = 600.0, 600.0, 16000


def part(meeting: str) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    x, sr = sf.read(AMI / f"{meeting}.wav", dtype="float32")
    assert sr == SR and x.ndim == 1, (meeting, sr, x.shape)
    start = min(FROM_S, len(x) / SR - PART_S)
    x = x[int(start * SR):int((start + PART_S) * SR)]
    turns = []
    for line in (AMI / f"{meeting}.rttm").read_text().splitlines():
        f = line.split()
        if len(f) < 8 or f[0] != "SPEAKER":
            continue
        t0, dur, spk = float(f[3]), float(f[4]), f[7]
        a, b = max(t0, start), min(t0 + dur, start + PART_S)
        if b > a:
            turns.append((a - start, b - start, spk))
    return x, turns


def build(a: str, b: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"{a}+{b}"
    xa, ta = part(a)
    xb, tb = part(b)
    assert not {s for *_, s in ta} & {s for *_, s in tb}, "the two meetings share a speaker"
    sf.write(OUT / f"{name}.wav", np.concatenate([xa, xb]), SR, subtype="PCM_16")
    lines = [f"SPEAKER {name} 1 {t0:.3f} {t1 - t0:.3f} <NA> <NA> {s} <NA> <NA>"
             for t0, t1, s in ta + [(t0 + len(xa) / SR, t1 + len(xa) / SR, s) for t0, t1, s in tb]]
    (OUT / f"{name}.rttm").write_text("\n".join(lines) + "\n")
    return OUT / f"{name}.wav"


def main() -> None:
    for kind, pairs in PAIRS.items():
        for a, b in pairs:
            p = build(a, b)
            print(kind, p, f"{sf.info(p).duration / 60:.1f} min")


if __name__ == "__main__":
    main()
