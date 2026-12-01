"""A feed whose audio is pushed in by someone else (the Chrome extension over the WebSocket)."""
from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from lcf.interfaces import AudioBlock

SR = 16000


class PushSource:
    realtime = True

    def __init__(self, stream_id: str = "tab", label: str = "browser tab", channel: str = "remote",
                 block_ms: int = 20) -> None:
        self.stream_id, self.label, self.channel = stream_id, label, channel
        self.block = SR * block_ms // 1000
        self._buf = np.zeros(0, np.float32)
        self._on_block: Callable[[AudioBlock], None] | None = None
        self._on_state: Callable[[str, str], None] = lambda s, d: None
        self._done = threading.Event()
        self._lock = threading.Lock()
        self.samples_in = 0

    def start(self, on_block, on_state=lambda s, d: None) -> None:
        self._on_block, self._on_state = on_block, on_state
        on_state("attached", self.label)

    def push(self, samples: np.ndarray) -> None:
        """Called with each received chunk (float32, 16 kHz mono). Splits into 20 ms blocks; each
        block is stamped with when its last sample must have arrived."""
        if self._done.is_set() or self._on_block is None:
            return
        now = time.monotonic_ns()
        with self._lock:
            buf = np.concatenate([self._buf, np.asarray(samples, np.float32).reshape(-1)])
            n = buf.shape[0] // self.block
            for i in range(n):
                left = buf.shape[0] - (i + 1) * self.block      # samples after this block
                self._on_block(AudioBlock(buf[i * self.block:(i + 1) * self.block].copy(),
                                          now - left * 1_000_000_000 // SR))
            self._buf = buf[n * self.block:]
            self.samples_in += n * self.block

    def stop(self) -> None:
        if not self._done.is_set():
            self._done.set()
            self._on_state("detached", "browser stopped sending")

    @property
    def finished(self) -> bool:
        return self._done.is_set()
