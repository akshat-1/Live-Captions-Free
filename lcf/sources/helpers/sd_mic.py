"""Microphone capture with PortAudio (sounddevice): Windows and macOS (Linux uses PipeWire).

    python -m lcf.sources.helpers.sd_mic [--device NAME_OR_INDEX]   ->  16 kHz mono float32 on stdout

Opens the device at its own rate and converts to 16 kHz mono (some Windows drivers refuse 16 kHz).
macOS asks for microphone permission the first time.
"""
from __future__ import annotations

import argparse
import queue
import sys

from lcf.sources.helpers import PcmWriter, Resampler


def list_inputs() -> tuple[list[dict], int | None]:
    """Input devices of the default host API (Windows lists each device once per API otherwise)."""
    import sounddevice as sd
    default_in = sd.default.device[0] if sd.default.device else None
    api = sd.default.hostapi
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and (api is None or api < 0 or d["hostapi"] == api):
            out.append({"index": i, "name": d["name"], "rate": int(d["default_samplerate"])})
    return out, (default_in if isinstance(default_in, int) and default_in >= 0 else None)


def resolve(device: str | None):
    if device in (None, "", "default"):
        return None
    if str(device).isdigit():
        return int(device)
    devs, _ = list_inputs()
    want = str(device).lower()
    for d in devs:
        if d["name"].lower() == want:
            return d["index"]
    for d in devs:
        if want in d["name"].lower():
            return d["index"]
    raise LookupError(f"no microphone matching {device!r}")


def run(device: str | None) -> int:
    import sounddevice as sd
    dev = resolve(device)
    info = sd.query_devices(dev, "input")
    rate = int(info["default_samplerate"])
    rs = Resampler(rate, 1)
    q: queue.Queue = queue.Queue(maxsize=200)

    def cb(indata, frames, t, status):
        try:
            q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    out = PcmWriter()
    with sd.InputStream(device=dev, channels=1, samplerate=rate, dtype="float32", blocksize=rate // 50,
                        callback=cb):
        try:
            while True:
                out.write(rs.process(q.get()))
        except (BrokenPipeError, KeyboardInterrupt):
            return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="sd_mic", description=__doc__)
    p.add_argument("--device")
    p.add_argument("--list", action="store_true")
    a = p.parse_args(argv)
    try:
        if a.list:
            devs, default = list_inputs()
            for d in devs:
                print(("*" if d["index"] == default else " "), d["index"], d["name"], d["rate"])
            return 0
        return run(a.device)
    except Exception as e:
        print(f"microphone failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
