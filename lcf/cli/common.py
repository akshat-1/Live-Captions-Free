"""Shared CLI helpers: build sources from arguments."""
from __future__ import annotations

import argparse
import logging


def add_source_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("feed (pick one)")
    g.add_argument("--file", help="replay a local audio/video file (Mode C test harness)")
    g.add_argument("--speed", type=float, default=1.0, help="replay speed: 1 = real time, 0 = as fast as possible")
    g.add_argument("--start", type=float, default=None, help="replay: start offset (s)")
    g.add_argument("--duration", type=float, default=None, help="replay: only this many seconds")
    g.add_argument("--app", help="capture one application's audio (name, PID or PipeWire serial)")
    g.add_argument("--url", help="live stream URL or ffmpeg input (HLS/RTSP/RTMP/device)")
    p.add_argument("--mic", nargs="?", const="default", default=None,
                   help="also capture the microphone as 'You' (optionally a PipeWire source name)")


def build_sources(a) -> list:
    from lcf.sources.ffmpeg_stream import FFmpegStreamSource
    from lcf.sources.pipewire_app import MicSource, PipeWireAppSource
    from lcf.sources.replay import FileReplaySource

    srcs = []
    if a.file:
        srcs.append(FileReplaySource(a.file, speed=a.speed, start_s=a.start, duration_s=a.duration))
    elif a.app:
        srcs.append(PipeWireAppSource(a.app))
    elif a.url:
        srcs.append(FFmpegStreamSource(a.url))
    if a.mic:
        srcs.append(MicSource(None if a.mic == "default" else a.mic))
    if not srcs:
        raise SystemExit("choose a feed: --file, --app or --url (see --help)")
    return srcs


def setup_logging(verbose: bool, quiet_console: bool = False) -> None:
    level = logging.DEBUG if verbose else (logging.WARNING if quiet_console else logging.INFO)
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
