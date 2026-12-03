"""Mode C test harness: replay a local audio/video file as if it were a live feed.

speed=1.0 replays at exactly real time (deterministic pacing against the monotonic clock), so
latency numbers measured on a replay match what a live feed would see. speed=0 decodes as fast as
possible and timestamps purely by sample count (for quick accuracy runs).
"""
from __future__ import annotations

from pathlib import Path

from lcf.sources.base import SubprocessPCMSource


def ffmpeg_decode_cmd(src: str, extra_input_args: list[str] | None = None,
                      start_s: float | None = None, duration_s: float | None = None) -> list[str]:
    from lcf import platform
    cmd = [platform.ffmpeg(), "-nostdin", "-hide_banner", "-loglevel", "error"]
    if start_s:
        cmd += ["-ss", f"{start_s:.3f}"]
    cmd += list(extra_input_args or [])
    cmd += ["-i", src]
    if duration_s:
        cmd += ["-t", f"{duration_s:.3f}"]
    cmd += ["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
    return cmd


class FileReplaySource(SubprocessPCMSource):
    def __init__(self, path: str | Path, speed: float = 1.0, stream_id: str = "replay",
                 start_s: float | None = None, duration_s: float | None = None,
                 block_ms: int = 20, channel: str = "remote") -> None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        super().__init__(stream_id=stream_id, channel=channel,  # type: ignore[arg-type]
                         label=f"file: {path.name}", block_ms=block_ms,
                         pace=speed, realtime=speed > 0)
        self.path = path
        self.start_s = start_s
        self.duration_s = duration_s

    def command(self) -> list[str]:
        return ffmpeg_decode_cmd(str(self.path), start_s=self.start_s, duration_s=self.duration_s)
