"""lcf-engine: run live captioning on a feed and show captions in the terminal.

Examples
  lcf-engine --file testdata/ES2004a.Mix-Headset.wav --duration 120
  lcf-engine --app firefox --mic
  lcf-engine --url rtsp://camera/stream
"""
from __future__ import annotations

import argparse

from lcf.cli.common import add_source_args, build_sources, setup_logging


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lcf-engine", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_source_args(p)
    p.add_argument("--config", help="TOML file overriding config/default.toml")
    p.add_argument("--cpu", action="store_true", help="run ASR + diarizer on CPU (slow; int8 ASR)")
    p.add_argument("--asr-device", choices=["cuda", "cpu"], help="override the ASR device")
    p.add_argument("--diar-device", choices=["cuda", "cpu"], help="override the diarizer device")
    p.add_argument("--no-diar", action="store_true", help="disable speaker diarization")
    p.add_argument("--lang", help="caption language code (see `lcf-models languages`)")
    p.add_argument("--log", help="JSONL event log path (default logs/session-*.jsonl)")
    p.add_argument("--plain", action="store_true", help="print committed lines instead of the live view")
    p.add_argument("--max-seconds", type=float, default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    setup_logging(a.verbose, quiet_console=not a.plain)

    from lcf.config import load_settings
    from lcf.engine import Engine
    from lcf.sinks.console import ConsoleSink
    from lcf.sinks.jsonl import JsonlSink

    over: dict = {}
    if a.cpu:
        over = {"asr": {"provider": "cpu"}, "diar": {"provider": "cpu"}}
    if a.asr_device:
        over.setdefault("asr", {})["provider"] = a.asr_device
    if a.diar_device:
        over.setdefault("diar", {})["provider"] = a.diar_device
    if a.no_diar:
        over.setdefault("diar", {})["enabled"] = False
    if a.lang:
        over.setdefault("runtime", {})["language"] = a.lang
    settings = load_settings(a.config, **over)
    jsonl = JsonlSink(a.log, settings.output.log_dir)
    sinks = [jsonl]
    if a.plain:
        sinks.append(PlainPrinter())
    else:
        sinks.append(ConsoleSink())
    eng = Engine(settings, build_sources(a), sinks)
    for n in eng.notices:
        print(f"note: {n}", flush=True)
    eng.run(max_seconds=a.max_seconds)
    print(f"\nsession log: {jsonl.path}")
    if eng.errors:
        raise SystemExit("errors: " + "; ".join(eng.errors))


class PlainPrinter:
    """Prints each caption line once it is finished (or replaced by a newer line)."""

    def __init__(self) -> None:
        self._last = None

    def emit(self, ev) -> None:
        from lcf.events import Commit, Relabel
        if isinstance(ev, Commit):
            if self._last is not None and self._last.seg_id != ev.seg_id:
                self._print(self._last)
            self._last = ev
        elif isinstance(ev, Relabel):
            print(f"   (relabel {ev.seg_ids}: {ev.old_speaker} -> {ev.new_speaker})", flush=True)

    @staticmethod
    def _print(c) -> None:
        print(f"[{c.t0:8.2f}-{c.t1:8.2f}] {c.speaker:>10}: {c.text}", flush=True)

    def close(self) -> None:
        if self._last is not None:
            self._print(self._last)


if __name__ == "__main__":
    main()
