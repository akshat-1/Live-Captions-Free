"""Mode C live input: HLS / RTSP / RTMP / HTTP streams or capture devices, via ffmpeg.

Reconnects automatically when the stream drops (state goes "detached" then "attached" again).
"""
from __future__ import annotations

from lcf.sources.base import SubprocessPCMSource
from lcf.sources.replay import ffmpeg_decode_cmd


class FFmpegStreamSource(SubprocessPCMSource):
    restart_on_exit = True

    def __init__(self, url: str, stream_id: str = "stream", input_args: list[str] | None = None,
                 block_ms: int = 20, channel: str = "remote") -> None:
        super().__init__(stream_id=stream_id, channel=channel,  # type: ignore[arg-type]
                         label=f"stream: {url}", block_ms=block_ms, pace=0.0, realtime=True)
        self.url = url
        self.input_args = list(input_args or [])
        if not self.input_args and url.startswith("rtsp://"):
            self.input_args = ["-rtsp_transport", "tcp"]
        # keep ffmpeg's own buffering low for live inputs
        self.input_args = ["-fflags", "nobuffer", "-flags", "low_delay"] + self.input_args

    def command(self) -> list[str]:
        return ffmpeg_decode_cmd(self.url, extra_input_args=self.input_args)
