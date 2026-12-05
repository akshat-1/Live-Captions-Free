"""Saves every session to SQLite: which feeds were attached and every caption line with its speaker.

One row per caption line (`segments`), updated in place when the line grows (Commit upsert) or its
speaker is corrected (Relabel). Writes happen on a background thread in small batches so the
engine never waits for the disk.
"""
from __future__ import annotations

import json
import logging
import queue
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from lcf.events import Commit, Feeds, Relabel, SpeakerNames

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    started_at REAL NOT NULL,        -- unix seconds
    ended_at REAL,
    clock_epoch REAL NOT NULL,       -- unix time of session-clock 0 (event times are session s)
    title TEXT
);
CREATE TABLE IF NOT EXISTS feeds (
    session_id TEXT NOT NULL,
    stream_id TEXT NOT NULL,
    label TEXT,
    local INTEGER DEFAULT 0,
    attached_at REAL,                -- session seconds
    detached_at REAL,
    PRIMARY KEY (session_id, stream_id)
);
CREATE TABLE IF NOT EXISTS segments (
    session_id TEXT NOT NULL,
    seg_id TEXT NOT NULL,
    stream_id TEXT NOT NULL,
    speaker TEXT NOT NULL,
    speaker_conf REAL,
    t0 REAL NOT NULL,                -- session seconds
    t1 REAL NOT NULL,
    text TEXT NOT NULL,
    words TEXT,                      -- JSON [{w,t0,t1}]
    PRIMARY KEY (session_id, seg_id)
);
CREATE INDEX IF NOT EXISTS segments_time ON segments (session_id, t0);
CREATE TABLE IF NOT EXISTS speaker_names (
    session_id TEXT NOT NULL,
    stream_id TEXT NOT NULL,
    label TEXT NOT NULL,             -- SPEAKER_01 ...
    name TEXT NOT NULL,
    profile_id TEXT,
    PRIMARY KEY (session_id, stream_id, label)
);
-- names over time (after the diarizer skipped ahead names apply from valid_from on; earlier lines
-- keep theirs). valid_from NULL: the whole stream. speaker_names holds the latest mapping.
CREATE TABLE IF NOT EXISTS speaker_name_history (
    session_id TEXT NOT NULL,
    stream_id TEXT NOT NULL,
    valid_from REAL,
    names TEXT NOT NULL              -- JSON {label: name}
);
CREATE INDEX IF NOT EXISTS speaker_name_history_s ON speaker_name_history (session_id, stream_id);
"""


def name_history(db: sqlite3.Connection, session_id: str):
    """lcf.names.NameHistory for a session, or None for sessions recorded before names had times."""
    from lcf.names import NameHistory
    rows = db.execute("SELECT stream_id, valid_from, names FROM speaker_name_history WHERE session_id = ? "
                      "ORDER BY rowid", (session_id,)).fetchall()
    if not rows:
        return None
    h = NameHistory()
    for stream, vf, names in rows:
        h.apply(stream, json.loads(names), vf)
    return h


def connect(path: str | Path) -> sqlite3.Connection:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(p), check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript(SCHEMA)
    return db


class SqliteSink:
    """CaptionEventSink writing one session. `clock` returns current session seconds."""

    def __init__(self, path: str | Path, clock, title: str | None = None,
                 flush_s: float = 0.5, max_queue: int = 20000) -> None:
        self.path = Path(path).expanduser()
        self.session_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self._clock = clock
        self._q: queue.Queue = queue.Queue(maxsize=max_queue)
        self._flush_s = flush_s
        self._feeds: dict[str, dict] = {}
        db = connect(self.path)
        now = time.time()
        db.execute("INSERT INTO sessions (id, started_at, clock_epoch, title) VALUES (?, ?, ?, ?)",
                   (self.session_id, now, now - clock(), title))
        db.commit()
        db.close()
        self._closed = False
        self._t = threading.Thread(target=self._run, name="sqlite", daemon=True)
        self._t.start()

    # sink API (engine thread) -----------------------------------------------------------------
    def emit(self, ev) -> None:
        if isinstance(ev, (Commit, Relabel, Feeds, SpeakerNames)):
            try:
                self._q.put(ev, timeout=2.0)       # captions must not be lost; the disk is fast
            except queue.Full:
                log.error("session writer is stuck; dropping %s", ev.type)

    def sync(self, timeout: float = 5.0) -> None:
        """Wait until everything emitted so far is on disk (for exports of a live session)."""
        done = threading.Event()
        self._q.put(done)
        done.wait(timeout)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._q.put(None)
        self._t.join(timeout=10)

    # writer thread ------------------------------------------------------------------------------
    def _run(self) -> None:
        db = connect(self.path)
        stop = False
        while not stop:
            batch = []
            try:
                batch.append(self._q.get(timeout=self._flush_s))
                while True:
                    batch.append(self._q.get_nowait())
            except queue.Empty:
                pass
            if None in batch:
                stop = True
                batch = [e for e in batch if e is not None]
            marks = [e for e in batch if isinstance(e, threading.Event)]
            batch = [e for e in batch if not isinstance(e, threading.Event)]
            if not batch:
                for m in marks:
                    m.set()
                continue
            try:
                for ev in batch:
                    self._write(db, ev)
                db.commit()
            except Exception:
                log.exception("session writer failed")
            for m in marks:
                m.set()
        db.execute("UPDATE sessions SET ended_at = ? WHERE id = ?", (time.time(), self.session_id))
        now = self._clock()
        db.execute("UPDATE feeds SET detached_at = ? WHERE session_id = ? AND detached_at IS NULL",
                   (now, self.session_id))
        db.commit()
        db.close()

    def _write(self, db: sqlite3.Connection, ev) -> None:
        sid = self.session_id
        if isinstance(ev, Commit):
            db.execute(
                "INSERT INTO segments (session_id, seg_id, stream_id, speaker, speaker_conf, t0, t1, text, words)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT (session_id, seg_id) DO UPDATE SET"
                " speaker=excluded.speaker, speaker_conf=excluded.speaker_conf, t0=excluded.t0,"
                " t1=excluded.t1, text=excluded.text, words=excluded.words",
                (sid, ev.seg_id, ev.stream_id, ev.speaker, ev.speaker_conf, ev.t0, ev.t1, ev.text,
                 json.dumps([{"w": w.w, "t0": w.t0, "t1": w.t1} for w in ev.words])))
        elif isinstance(ev, Relabel):
            db.executemany("UPDATE segments SET speaker = ? WHERE session_id = ? AND seg_id = ?",
                           [(ev.new_speaker, sid, s) for s in ev.seg_ids])
        elif isinstance(ev, SpeakerNames):
            db.execute("DELETE FROM speaker_names WHERE session_id = ? AND stream_id = ?", (sid, ev.stream_id))
            db.executemany("INSERT INTO speaker_names (session_id, stream_id, label, name, profile_id) VALUES (?, ?, ?, ?, ?)",
                           [(sid, ev.stream_id, lab, n.name, n.profile_id) for lab, n in ev.names.items()])
            if ev.valid_from is None:
                db.execute("DELETE FROM speaker_name_history WHERE session_id = ? AND stream_id = ?",
                           (sid, ev.stream_id))
            else:
                db.execute("DELETE FROM speaker_name_history WHERE session_id = ? AND stream_id = ? "
                           "AND valid_from >= ?", (sid, ev.stream_id, ev.valid_from))
            db.execute("INSERT INTO speaker_name_history (session_id, stream_id, valid_from, names) VALUES (?, ?, ?, ?)",
                       (sid, ev.stream_id, ev.valid_from, json.dumps({lab: n.name for lab, n in ev.names.items()})))
        elif isinstance(ev, Feeds):
            now = ev.t_emit
            current = {f.stream_id: f for f in ev.feeds}
            for f in ev.feeds:
                if f.stream_id not in self._feeds:
                    db.execute("INSERT OR IGNORE INTO feeds (session_id, stream_id, label, local, attached_at)"
                               " VALUES (?, ?, ?, ?, ?)", (sid, f.stream_id, f.label, int(f.local), now))
                elif self._feeds[f.stream_id]["label"] != f.label:
                    db.execute("UPDATE feeds SET label = ? WHERE session_id = ? AND stream_id = ?",
                               (f.label, sid, f.stream_id))
            for gone in set(self._feeds) - set(current):
                db.execute("UPDATE feeds SET detached_at = ? WHERE session_id = ? AND stream_id = ?",
                           (now, sid, gone))
            self._feeds = {k: {"label": v.label} for k, v in current.items()}
