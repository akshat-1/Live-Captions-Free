"""What the caption bar shows, computed from daemon events (plain Python, no Qt: unit-testable).

Rows, oldest first: the last finished caption lines (speaker pill + text), then one live row with
the not-yet-confirmed words in grey italics, or a "speaking…" marker while voice is detected but no
words exist yet. Lines disappear after `linger_s` without new speech.
"""
from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass

from lcf.names import NameHistory

PALETTE = ["#3b82f6", "#f59e0b", "#a855f7", "#ef4444", "#14b8a6", "#ec4899", "#84cc16", "#f97316"]
YOU = "#22c55e"


def speaker_color(name: str) -> str:
    if name == "You":
        return YOU
    if name.startswith("SPEAKER_") and name[8:].isdigit():
        return PALETTE[(int(name[8:]) - 1) % len(PALETTE)]
    return PALETTE[sum(map(ord, name)) % len(PALETTE)]


def short_speaker(name: str) -> str:
    """SPEAKER_01 -> S1 would hide meaning; keep 'Speaker 1' readable."""
    if name.startswith("SPEAKER_") and name[8:].isdigit():
        return f"Speaker {int(name[8:])}"
    if name == "SPEAKER_??":
        return "Speaker ?"
    return name


@dataclass
class Row:
    kind: str                      # "line" | "live" | "speaking"
    text: str = ""
    speaker: str | None = None
    color: str | None = None
    stream_id: str = ""
    label: str | None = None       # diarizer label behind `speaker` (for click-to-name)


class CaptionModel:
    def __init__(self, max_lines: int = 2, linger_s: float = 8.0, max_chars: int = 140,
                 clock=time.monotonic) -> None:
        self.max_lines, self.linger_s, self.max_chars = max_lines, linger_s, max_chars
        self.clock = clock
        self.segs: OrderedDict[str, dict] = OrderedDict()
        self.tent: dict[str, str] = {}
        self.speaking: dict[str, tuple[bool, str | None]] = {}
        self.feeds: list[dict] = []
        self.status: dict[str, dict] = {}
        self.last_activity = clock()
        self.connected = False
        self.names = NameHistory()                      # stream -> {SPEAKER_01: "Alex"} by line start

    def on_event(self, ev: dict) -> bool:
        """Apply one event; True if the display may have changed."""
        t = ev.get("type")
        now = self.clock()
        if t == "commit":
            self.segs[ev["seg_id"]] = {"speaker": ev["speaker"], "text": ev["text"],
                                       "stream_id": ev.get("stream_id", ""), "t0": ev.get("t0")}
            self.segs.move_to_end(ev["seg_id"])
            while len(self.segs) > 12:
                self.segs.popitem(last=False)
            self.last_activity = now
            return True
        if t == "relabel":
            hit = False
            for sid in ev.get("seg_ids", []):
                if sid in self.segs:
                    self.segs[sid]["speaker"] = ev["new_speaker"]
                    hit = True
            return hit
        if t == "tentative":
            sid = ev.get("stream_id", "")
            changed = self.tent.get(sid, "") != ev.get("text", "")
            self.tent[sid] = ev.get("text", "")
            if (ev.get("text") or "").strip():
                self.last_activity = now
            return changed
        if t == "activity":
            sid = ev.get("stream_id", "")
            self.speaking[sid] = (ev.get("state") == "start", ev.get("speaker_hint"))
            if ev.get("state") == "start":
                self.last_activity = now
            else:
                self.tent.pop(sid, None)
            return True
        if t == "names":
            new = {lab: n["name"] for lab, n in (ev.get("names") or {}).items()}
            return self.names.apply(ev.get("stream_id", ""), new, ev.get("valid_from"))
        if t == "feeds":
            self.feeds = ev.get("feeds", [])
            live = {f["stream_id"] for f in self.feeds}
            for d in (self.tent, self.speaking, self.names):
                for k in [k for k in d.keys() if k not in live]:
                    d.pop(k)
            return True
        if t == "status":
            sid = (ev.get("detail") or {}).get("stream", ev.get("feed", ""))
            old = self.status.get(sid, {})
            self.status[sid] = {"state": ev.get("state"), "lag_ms": ev.get("lag_ms", 0.0)}
            return old.get("state") != ev.get("state") or (old.get("lag_ms", 0) > 1500) != (ev.get("lag_ms", 0) > 1500)
        return False

    def _clip(self, text: str) -> str:
        if len(text) <= self.max_chars:
            return text
        cut = text[-self.max_chars:]
        return "…" + cut[cut.find(" ") + 1:] if " " in cut else "…" + cut

    def rows(self) -> list[Row]:
        now = self.clock()
        out: list[Row] = []
        stale = now - self.last_activity > self.linger_s
        if not stale:
            for seg in list(self.segs.values())[-self.max_lines:]:
                label = seg["speaker"]
                shown = self.names.name(seg["stream_id"], label, seg.get("t0")) or label
                out.append(Row("line", self._clip(seg["text"]), shown, speaker_color(label),
                               seg["stream_id"], label))
        for sid, text in self.tent.items():
            if text and text.strip():
                out.append(Row("live", self._clip(text), stream_id=sid))
        live_streams = {r.stream_id for r in out if r.kind == "live"}
        for sid, (on, hint) in self.speaking.items():
            if on and sid not in live_streams:
                out.append(Row("speaking", "speaking…", hint, speaker_color(hint) if hint else None, sid))
        return out

    def status_line(self) -> str:
        """Only what needs attention: paused, falling behind. Empty when all is well."""
        out = []
        for f in self.feeds:
            st = self.status.get(f["stream_id"], {})
            if f.get("state") == "paused":
                out.append("Paused")
            elif st.get("lag_ms", 0) > 1500:
                out.append(f"{st['lag_ms'] / 1000:.1f} s behind")
        return " · ".join(dict.fromkeys(out))

    def speakers(self) -> list[tuple[str, str, str]]:
        """(stream_id, label, shown name) of every speaker in the recent lines, newest first."""
        seen, out = set(), []
        for seg in reversed(self.segs.values()):
            key = (seg["stream_id"], seg["speaker"])
            if key not in seen and seg["speaker"].startswith("SPEAKER_") and seg["speaker"] != "SPEAKER_??":
                seen.add(key)
                out.append((key[0], key[1], self.names.name(key[0], key[1]) or key[1]))
        return out

    def chip(self) -> str:
        """Small status text: feed name, paused, lag warning, offline."""
        if not self.connected:
            return "captions offline — start lcf-daemon"
        if not self.feeds:
            return "no feed attached — tray menu → Attach"
        parts = []
        for f in self.feeds:
            label = f["label"].split(": ", 1)[-1][:40]
            st = self.status.get(f["stream_id"], {})
            extra = " · paused" if f.get("state") == "paused" else ""
            if st.get("lag_ms", 0) > 1500:
                extra += f" · {st['lag_ms'] / 1000:.1f} s behind"
            parts.append(("🎤 " if f.get("local") else "") + label + extra)
        return "   ".join(parts)
