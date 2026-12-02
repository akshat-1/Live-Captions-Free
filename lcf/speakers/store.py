"""Saved voices (SpeakerProfileStore): a name and a running-mean voice fingerprint per person,
stored locally in the sessions database. Nothing leaves the machine; `forget` deletes a voice."""
from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from lcf.interfaces import SpeakerProfile

SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    centroid BLOB,              -- float32 unit vector, NULL until enough clean speech was heard
    n_updates INTEGER DEFAULT 0,
    created REAL, updated REAL
);
"""


class ProfileStore:
    def __init__(self, path: str | Path, max_weight: int = 30) -> None:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(p), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()
        self.max_weight = max_weight
        self._cache: dict[str, SpeakerProfile] = {}
        self._load()

    def _load(self) -> None:
        with self._lock:
            self._cache.clear()
            for pid, name, blob, n in self._db.execute("SELECT id, name, centroid, n_updates FROM profiles"):
                c = np.frombuffer(blob, dtype=np.float32).copy() if blob else None
                self._cache[pid] = SpeakerProfile(pid, name, c, int(n or 0))

    # ---- queries ---------------------------------------------------------------------------
    def all(self) -> list[SpeakerProfile]:
        with self._lock:
            return list(self._cache.values())

    def get(self, pid: str) -> SpeakerProfile | None:
        return self._cache.get(pid)

    def by_name(self, name: str) -> SpeakerProfile | None:
        n = name.strip().lower()
        return next((p for p in self.all() if p.name.lower() == n), None)

    def match(self, emb: np.ndarray, exclude: set[str] | None = None
              ) -> tuple[SpeakerProfile | None, float, float]:
        """(best profile, its cosine similarity, similarity of the runner-up)."""
        best, s1, s2 = None, -1.0, -1.0
        for p in self.all():
            if p.centroid is None or (exclude and p.profile_id in exclude):
                continue
            s = float(np.dot(p.centroid, emb))
            if s > s1:
                best, s1, s2 = p, s, s1
            elif s > s2:
                s2 = s
        return best, s1, s2

    # ---- changes ---------------------------------------------------------------------------
    def create(self, name: str, emb: np.ndarray | None = None) -> SpeakerProfile:
        p = SpeakerProfile(uuid.uuid4().hex[:12], name.strip(), None if emb is None else emb.astype(np.float32), 1 if emb is not None else 0)
        with self._lock:
            self._db.execute("INSERT INTO profiles (id, name, centroid, n_updates, created, updated) VALUES (?, ?, ?, ?, ?, ?)",
                             (p.profile_id, p.name, None if p.centroid is None else p.centroid.tobytes(),
                              p.n_updates, time.time(), time.time()))
            self._db.commit()
            self._cache[p.profile_id] = p
        return p

    def update(self, pid: str, emb: np.ndarray) -> None:
        """Fold a new clean-speech fingerprint into the saved voice (bounded running mean, so the
        voice adapts slowly to a new microphone / room)."""
        with self._lock:
            p = self._cache.get(pid)
            if p is None:
                return
            if p.centroid is None:
                c, n = emb.astype(np.float32), 1
            else:
                w = min(p.n_updates, self.max_weight)
                c = p.centroid * w + emb
                n = p.n_updates + 1
            c = (c / max(float(np.linalg.norm(c)), 1e-9)).astype(np.float32)
            p.centroid, p.n_updates = c, n
            self._db.execute("UPDATE profiles SET centroid = ?, n_updates = ?, updated = ? WHERE id = ?",
                             (c.tobytes(), n, time.time(), pid))
            self._db.commit()

    def rename(self, pid: str, name: str) -> None:
        with self._lock:
            if pid in self._cache:
                self._cache[pid].name = name.strip()
                self._db.execute("UPDATE profiles SET name = ?, updated = ? WHERE id = ?", (name.strip(), time.time(), pid))
                self._db.commit()

    def forget(self, pid: str) -> bool:
        with self._lock:
            if self._cache.pop(pid, None) is None:
                return False
            self._db.execute("DELETE FROM profiles WHERE id = ?", (pid,))
            self._db.commit()
            return True

    def close(self) -> None:
        self._db.close()
