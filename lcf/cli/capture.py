"""lcf-capture: list feeds, or capture one to a WAV file with live level meters (no ML).

  lcf-capture --list
  lcf-capture --app firefox --seconds 30 --out cap.wav
  lcf-capture --file talk.mp4 --mic --seconds 20 --out cap.wav   (mic saved as cap.mic.wav)
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from lcf.cli.common import add_source_args, build_sources, setup_logging


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lcf-capture", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="list apps playing audio and microphones")
    add_source_args(p)
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--out", help="WAV path to save the capture")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    setup_logging(a.verbose, quiet_console=True)

    if a.list:
        from lcf.sources import capture
        apps = capture.list_apps()
        mics, default = capture.list_mics()
        print(f"Apps with audio via {capture.backend()} (use --app <name|pid|serial>):")
        for n in apps:
            print(f"  serial {n.serial:<5} pid {n.pid or '-':<7} {n.state:<9} {n.label}")
        if not apps:
            print("  (none right now)")
        print("Microphones (use --mic <name>):")
        for n in mics:
            star = "*" if n.node_name == default else " "
            print(f" {star} {n.node_name}")
        return

    srcs = build_sources(a)
    bufs: dict[str, list[np.ndarray]] = {s.stream_id: [] for s in srcs}
    for s in srcs:
        s.start(lambda b, sid=s.stream_id: bufs[sid].append(b.samples),
                lambda st, d, sid=s.stream_id: print(f"\n[{sid}] {st}: {d}"))
    t0 = time.monotonic()
    try:
        while time.monotonic() - t0 < a.seconds and not all(s.finished for s in srcs):
            time.sleep(0.25)
            meters = []
            for sid, b in bufs.items():
                last = np.concatenate(b[-12:]) if b else np.zeros(1)
                db = 20 * np.log10(np.sqrt((last ** 2).mean()) + 1e-9)
                bar = "#" * int(max(0, min(40, (db + 60) / 60 * 40)))
                meters.append(f"{sid}: {db:6.1f} dBFS {bar:<40}")
            print("\r" + " | ".join(meters), end="", flush=True)
    except KeyboardInterrupt:
        pass
    for s in srcs:
        s.stop()
    print()
    if a.out:
        import soundfile as sf
        for i, (sid, b) in enumerate(bufs.items()):
            x = np.concatenate(b) if b else np.zeros(0, np.float32)
            path = a.out if i == 0 else a.out.replace(".wav", f".{sid}.wav")
            sf.write(path, x, 16000)
            print(f"saved {path} ({x.size / 16000:.1f} s)")


if __name__ == "__main__":
    main()
