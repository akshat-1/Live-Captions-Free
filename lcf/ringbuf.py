"""Fixed-size audio ring buffer addressed by absolute sample index.

* One writer, any number of readers; each reader keeps its own absolute cursor.
* The writer never blocks. When the buffer is full the oldest audio is overwritten ("drop oldest");
  a reader that fell that far behind gets the oldest still-available data and is told how many
  samples it lost, so memory use is constant no matter how long a session runs.
"""
from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    def __init__(self, capacity: int, dtype: np.dtype | type = np.float32) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = int(capacity)
        self._buf = np.zeros(self.capacity, dtype=dtype)
        self._end = 0  # absolute index one past the newest sample
        self._cond = threading.Condition()
        self._closed = False

    # ---- writer -----------------------------------------------------------------------------
    def write(self, x: np.ndarray) -> int:
        """Append samples; returns the absolute index of x[0]."""
        x = np.asarray(x, dtype=self._buf.dtype).reshape(-1)
        with self._cond:
            start = self._end
            n = x.shape[0]
            if n >= self.capacity:  # keep only the newest `capacity` samples
                x = x[-self.capacity:]
                start_eff = self._end + n - self.capacity
            else:
                start_eff = self._end
            m = x.shape[0]
            pos = start_eff % self.capacity
            first = min(m, self.capacity - pos)
            self._buf[pos:pos + first] = x[:first]
            if first < m:
                self._buf[:m - first] = x[first:]
            self._end += n
            self._cond.notify_all()
            return start

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    # ---- readers ----------------------------------------------------------------------------
    @property
    def end(self) -> int:
        return self._end

    @property
    def oldest(self) -> int:
        return max(0, self._end - self.capacity)

    @property
    def closed(self) -> bool:
        return self._closed

    def read(self, start: int, n: int) -> tuple[np.ndarray, int]:
        """Read up to n samples beginning at absolute index ``start``.

        Returns (data, actual_start). actual_start > start means [start, actual_start) was
        overwritten before the reader got to it (the caller should count it as dropped).
        """
        with self._cond:
            oldest = max(0, self._end - self.capacity)
            actual = max(start, oldest)
            stop = min(actual + n, self._end)
            if stop <= actual:
                return np.zeros(0, dtype=self._buf.dtype), actual
            m = stop - actual
            pos = actual % self.capacity
            first = min(m, self.capacity - pos)
            out = np.empty(m, dtype=self._buf.dtype)
            out[:first] = self._buf[pos:pos + first]
            if first < m:
                out[first:] = self._buf[:m - first]
            return out, actual

    def wait_until(self, index: int, timeout: float | None = None) -> bool:
        """Block until at least ``index`` samples were ever written (or closed / timeout)."""
        with self._cond:
            return self._cond.wait_for(lambda: self._end >= index or self._closed, timeout=timeout) \
                and self._end >= index
