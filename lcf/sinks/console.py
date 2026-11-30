"""Live terminal captions: committed lines with coloured speaker tags, the tentative tail in grey
italics, and a one-line health bar. Rendering happens on its own timer, never in inference threads."""
from __future__ import annotations

import threading
from collections import OrderedDict

from rich.console import Console, Group
from rich.live import Live
from rich.text import Text

from lcf.events import Activity, Commit, Relabel, Status, Tentative

COLORS = ["cyan", "magenta", "yellow", "green", "bright_blue", "bright_red", "white"]


class ConsoleSink:
    def __init__(self, max_lines: int = 14, live: bool = True) -> None:
        self.max_lines = max_lines
        self.lines: OrderedDict[str, Commit] = OrderedDict()
        self.tentative: dict[str, str] = {}
        self.speaking: dict[str, str | None] = {}     # stream -> speaker hint while voice is active
        self.status: dict[str, Status] = {}
        self._colors: dict[str, str] = {}
        self._lock = threading.Lock()
        self.console = Console()
        self._live = Live(self._render(), console=self.console, refresh_per_second=15,
                          transient=False) if live else None
        if self._live:
            self._live.start()

    def _color(self, spk: str) -> str:
        if spk not in self._colors:
            self._colors[spk] = "bold green" if spk == "You" else COLORS[len(self._colors) % len(COLORS)]
        return self._colors[spk]

    def emit(self, ev) -> None:
        with self._lock:
            if isinstance(ev, Commit):
                self.lines[ev.seg_id] = ev
                self.lines.move_to_end(ev.seg_id)
                while len(self.lines) > 200:
                    self.lines.popitem(last=False)
            elif isinstance(ev, Relabel):
                for sid in ev.seg_ids:
                    if sid in self.lines:
                        self.lines[sid] = self.lines[sid].model_copy(update={"speaker": ev.new_speaker})
            elif isinstance(ev, Activity):
                if ev.state == "start":
                    self.speaking[ev.stream_id] = ev.speaker_hint
                else:
                    self.speaking.pop(ev.stream_id, None)
            elif isinstance(ev, Tentative):
                self.tentative[ev.stream_id] = ev.text
            elif isinstance(ev, Status):
                self.status[ev.feed] = ev
        if self._live:
            self._live.update(self._render())

    def _render(self):
        rows = []
        for c in list(self.lines.values())[-self.max_lines:]:
            t = Text()
            t.append(f" {c.speaker} ", style=f"reverse {self._color(c.speaker)}")
            t.append(f" {c.text}")
            rows.append(t)
        for sid in sorted(set(self.tentative) | set(self.speaking)):
            text = self.tentative.get(sid, "")
            if text:
                rows.append(Text(f"   … {text}", style="italic grey58"))
            elif sid in self.speaking:        # voice detected, words not recognised yet
                hint = self.speaking[sid]
                rows.append(Text(f"   {hint + ' ' if hint else ''}… speaking", style="italic grey50"))
        for feed, st in self.status.items():
            d = st.detail
            rows.append(Text(
                f"[{st.state}] {feed} | lag {st.lag_ms:.0f} ms | GPU {st.vram_mb:.0f} MB | RAM {st.rss_mb:.0f} MB"
                f" | drops {st.dropped_blocks} | words {d.get('words', 0)} | diar {d.get('diar_ms', '-')} ms",
                style="dim"))
        return Group(*rows) if rows else Text("waiting for speech…", style="dim")

    def close(self) -> None:
        if self._live:
            self._live.update(self._render())
            self._live.stop()
