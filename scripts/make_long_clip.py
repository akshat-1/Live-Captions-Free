"""G2b round 2: a 60-minute clip with the same four people, for the endurance run.

ES2004c (whole) + the start of ES2004d up to 60 min, from ~/.cache/lcf/ami (16 kHz mono).
Writes ~/.cache/lcf/ami/long60.wav / .rttm / .json (segments: meeting, offset in the clip, length).

  python scripts/make_long_clip.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf

AMI = Path.home() / ".cache/lcf/ami"
TOTAL_S = 3600.0


def main() -> None:
    parts, segs, rttm, off = [], [], [], 0.0
    for m in ("ES2004c", "ES2004d"):
        x, sr = sf.read(str(AMI / f"{m}.wav"), dtype="int16")
        assert sr == 16000 and x.ndim == 1
        take = min(len(x), int(round((TOTAL_S - off) * sr)))
        parts.append(x[:take])
        dur = take / sr
        segs.append({"meeting": m, "offset_s": round(off, 3), "duration_s": round(dur, 3)})
        for line in open(AMI / f"{m}.rttm"):
            f = line.split()
            t0, d = float(f[3]), float(f[4])
            if t0 >= dur:
                continue
            d = min(d, dur - t0)
            f[1], f[3], f[4] = "long60", f"{t0 + off:.3f}", f"{d:.3f}"
            rttm.append(" ".join(f))
        off += dur
        if off >= TOTAL_S - 1e-6:
            break
    sf.write(str(AMI / "long60.wav"), np.concatenate(parts), 16000, subtype="PCM_16")
    (AMI / "long60.rttm").write_text("\n".join(rttm) + "\n")
    (AMI / "long60.json").write_text(json.dumps({"segments": segs, "total_s": round(off, 3)}, indent=1))
    print(json.dumps(segs), round(off, 1), "s")


if __name__ == "__main__":
    main()
