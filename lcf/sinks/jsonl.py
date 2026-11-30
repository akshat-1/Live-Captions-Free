"""Write every event as one JSON line (the session log; also what the benchmarks read)."""
from __future__ import annotations

import time
from pathlib import Path

from lcf.events import to_json


class JsonlSink:
    def __init__(self, path: str | Path | None = None, log_dir: str = "logs") -> None:
        if path is None:
            d = Path(log_dir).expanduser()
            d.mkdir(parents=True, exist_ok=True)
            path = d / time.strftime("session-%Y%m%d-%H%M%S.jsonl")
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", buffering=1)

    def emit(self, event) -> None:
        self._f.write(to_json(event) + "\n")

    def close(self) -> None:
        self._f.close()


class MemorySink:
    """Keeps events in a list (tests and benchmarks)."""

    def __init__(self) -> None:
        self.events: list = []

    def emit(self, event) -> None:
        self.events.append(event)

    def close(self) -> None:
        pass
