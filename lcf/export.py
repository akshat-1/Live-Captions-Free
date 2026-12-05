"""Export a saved session as Markdown, SubRip (.srt) or WebVTT (.vtt), with speaker tags.

Times in subtitles are relative to the start of the chosen feed (so an .srt lines up with a
recording of that feed), or to the first caption when all feeds are exported together.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from lcf.sinks.sqlite import connect


@dataclass
class Line:
    stream_id: str
    speaker: str
    t0: float
    t1: float
    text: str


def list_sessions(db_path: str | Path, limit: int = 20) -> list[dict]:
    db = connect(db_path)
    rows = db.execute(
        "SELECT s.id, s.started_at, s.ended_at, s.title, COUNT(g.seg_id), "
        " (SELECT GROUP_CONCAT(label, ' | ') FROM feeds f WHERE f.session_id = s.id) "
        "FROM sessions s LEFT JOIN segments g ON g.session_id = s.id "
        "GROUP BY s.id ORDER BY s.started_at DESC LIMIT ?", (limit,)).fetchall()
    db.close()
    return [{"id": r[0], "started_at": r[1], "ended_at": r[2], "title": r[3], "lines": r[4],
             "feeds": r[5] or ""} for r in rows]


def resolve_session(db: sqlite3.Connection, session: str) -> str:
    if session in ("last", "latest", ""):
        r = db.execute("SELECT s.id FROM sessions s WHERE EXISTS (SELECT 1 FROM segments g WHERE "
                       "g.session_id = s.id) ORDER BY s.started_at DESC LIMIT 1").fetchone()
    else:
        r = db.execute("SELECT id FROM sessions WHERE id = ? OR id LIKE ? ORDER BY started_at DESC "
                       "LIMIT 1", (session, session + "%")).fetchone()
    if r is None:
        raise LookupError(f"no session {session!r}")
    return r[0]


def load(db_path: str | Path, session: str = "last", stream_id: str | None = None
         ) -> tuple[dict, list[Line], float]:
    """(session info, lines in time order, time origin in session seconds)."""
    db = connect(db_path)
    sid = resolve_session(db, session)
    s = db.execute("SELECT id, started_at, ended_at, clock_epoch, title FROM sessions WHERE id = ?",
                   (sid,)).fetchone()
    feeds = db.execute("SELECT stream_id, label, attached_at, detached_at FROM feeds "
                       "WHERE session_id = ? ORDER BY attached_at", (sid,)).fetchall()
    q = "SELECT stream_id, speaker, t0, t1, text FROM segments WHERE session_id = ?"
    args: list = [sid]
    if stream_id:
        q += " AND stream_id = ?"
        args.append(stream_id)
    names = {(st, lab): name for st, lab, name in
             db.execute("SELECT stream_id, label, name FROM speaker_names WHERE session_id = ?", (sid,))}
    from lcf.sinks.sqlite import name_history
    hist = name_history(db, sid)           # names by line start (after the diarizer skipped ahead)
    lines = [Line(*r) for r in db.execute(q + " ORDER BY t0", args).fetchall()]
    for ln in lines:                       # show the names given to speakers in this session
        n = names.get((ln.stream_id, ln.speaker)) if hist is None else hist.name(ln.stream_id, ln.speaker, ln.t0)
        ln.speaker = n or ln.speaker
    db.close()
    origin = lines[0].t0 if lines else 0.0
    if stream_id:
        att = next((f[2] for f in feeds if f[0] == stream_id and f[2] is not None), None)
        if att is not None:
            origin = min(att, origin) if lines else att
    info = {"id": s[0], "started_at": s[1], "ended_at": s[2], "clock_epoch": s[3], "title": s[4],
            "feeds": [{"stream_id": f[0], "label": f[1], "attached_at": f[2], "detached_at": f[3]}
                      for f in feeds]}
    return info, lines, origin


def _ts(t: float, sep: str) -> str:
    t = max(0.0, t)
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def _cues(lines: list[Line], origin: float) -> list[tuple[float, float, Line]]:
    """Subtitle cues: never overlapping, at least 0.7 s long when there is room."""
    out = []
    for i, ln in enumerate(lines):
        a, b = ln.t0 - origin, ln.t1 - origin
        nxt = lines[i + 1].t0 - origin if i + 1 < len(lines) else None
        b = max(b, a + 0.7)
        if nxt is not None:
            b = min(b, max(nxt - 0.001, a + 0.05))
        out.append((a, b, ln))
    return out


def to_srt(lines: list[Line], origin: float) -> str:
    parts = []
    for i, (a, b, ln) in enumerate(_cues(lines, origin), 1):
        parts.append(f"{i}\n{_ts(a, ',')} --> {_ts(b, ',')}\n{ln.speaker}: {ln.text}\n")
    return "\n".join(parts)


def to_vtt(lines: list[Line], origin: float) -> str:
    def esc(s: str) -> str:
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    parts = ["WEBVTT\n"]
    for a, b, ln in _cues(lines, origin):
        parts.append(f"{_ts(a, '.')} --> {_ts(b, '.')}\n<v {esc(ln.speaker)}>{esc(ln.text)}\n")
    return "\n".join(parts)


def to_markdown(info: dict, lines: list[Line], origin: float) -> str:
    start = time.strftime("%Y-%m-%d %H:%M", time.localtime(info["started_at"]))
    out = [f"# {info.get('title') or 'Captions'} — {start}", ""]
    if info["feeds"]:
        out.append("Feeds: " + "; ".join(f["label"] or f["stream_id"] for f in info["feeds"]))
        out.append("")
    prev = None
    for ln in lines:                       # merge consecutive lines of one speaker into a paragraph
        key = (ln.stream_id, ln.speaker)
        stamp = _ts(ln.t0 - origin, ".")[:8]
        if key != prev:
            out.append("")
            out.append(f"**{ln.speaker}** `{stamp}`  ")
            out.append(ln.text)
        else:
            out[-1] += " " + ln.text
        prev = key
    return "\n".join(out).strip() + "\n"


def export(db_path: str | Path, fmt: str, session: str = "last", stream_id: str | None = None) -> str:
    info, lines, origin = load(db_path, session, stream_id)
    if fmt == "srt":
        return to_srt(lines, origin)
    if fmt == "vtt":
        return to_vtt(lines, origin)
    if fmt in ("md", "markdown"):
        return to_markdown(info, lines, origin)
    raise ValueError(f"unknown format {fmt!r} (md, srt, vtt)")
