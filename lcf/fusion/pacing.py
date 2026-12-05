"""How long the fusion waits for speaker labels, from measured lag; and a backlog watchdog
(Milestone G2b). Used only for real-time sources (live feeds and 1x replays): in a max-speed or
slowed replay, session time and audio time don't advance together, so the numbers mean nothing.

Lag sample (taken each time the diarizer's coverage moves forward):

    staleness = session_now - end of the coverage *before* this output

A word ending at t1 needs coverage up to t1 + wait_after_word. It gets it at the first output that
moves coverage past that point, and at that moment coverage was older than `staleness`. So a word
waits at most staleness + wait_after_word after its end. (The plain lag, session_now - end of the
new frames, is reported too; it is smaller by one output chunk, 0.48 s, so using it would make the
wait too short for words near the end of a chunk.)

    max_wait = p95(staleness over the last 60 s) + wait_after_word + 200 ms, clamped to [1.5, 4] s

It starts at the configured value and, once 60 s of samples exist, is recomputed every 10 s; it can
go down as well as up.

Watchdog: backlog = session_now - coverage end, sampled every second. It fires when, over the last
10 samples, the backlog is above max_wait, its linear trend rises faster than 50 ms per second, and
at least 8 of the 9 changes are rises: the diarizer is falling further behind, not just busy.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class AdaptiveWait:
    def __init__(self, wait_after_word_ms: int, start_ms: int = 2500, lo_ms: int = 1500,
                 hi_ms: int = 4000, window_s: float = 60.0, every_s: float = 10.0,
                 margin_ms: int = 200) -> None:
        self.wait_after_word_ms, self.margin_ms = wait_after_word_ms, margin_ms
        self.lo, self.hi = lo_ms, hi_ms
        self.window_s, self.every_s = window_s, every_s
        self.value_ms = int(start_ms)
        self._samples: deque[tuple[float, float]] = deque()   # (session time, staleness s)
        self._first: float | None = None
        self._last_update: float | None = None

    def add(self, now: float, staleness_s: float) -> None:
        if self._first is None:
            self._first = now
        self._samples.append((now, staleness_s))

    def formula(self, p95_s: float) -> int:
        v = p95_s * 1000 + self.wait_after_word_ms + self.margin_ms
        return int(round(min(self.hi, max(self.lo, v))))

    def update(self, now: float) -> int | None:
        """New max_wait in ms when it is recomputed (every `every_s` after `window_s` of samples)."""
        while self._samples and self._samples[0][0] < now - self.window_s:
            self._samples.popleft()
        if self._first is None or now - self._first < self.window_s or not self._samples:
            return None
        if self._last_update is not None and now - self._last_update < self.every_s:
            return None
        self._last_update = now
        p95 = float(np.percentile([s for _, s in self._samples], 95))
        self.value_ms = self.formula(p95)
        return self.value_ms


class BacklogWatchdog:
    """Warns when speaker labels stay behind (G2b gate, round 2, amendment 2): the backlog is above
    max_wait in at least `min_above` of the last `n` 1 s samples and is not clearly recovering
    (slope > `recover_slope` ms/s), or the diarizer had to skip ahead (`force`). Slips shorter than
    `min_above` seconds never warn; at most one warning per `cooldown_s`."""

    def __init__(self, n: int = 25, min_above: int = 20, recover_slope: float = -50.0,
                 cooldown_s: float = 300.0) -> None:
        self.n, self.min_above, self.recover, self.cooldown = n, min_above, recover_slope, cooldown_s
        self._hist: deque[tuple[float, float]] = deque(maxlen=n)   # (session time, backlog ms)
        self.active = False             # currently behind (cleared once below max_wait again)
        self._last_fire: float | None = None
        self.fired = 0

    @staticmethod
    def slope(points) -> float:
        t = np.array([p[0] for p in points], dtype=np.float64)
        y = np.array([p[1] for p in points], dtype=np.float64)
        if t.size < 2 or np.ptp(t) == 0:
            return 0.0
        return float(np.polyfit(t, y, 1)[0])

    def behind(self, max_wait_ms: float) -> bool:
        pts = list(self._hist)
        above = sum(1 for p in pts if p[1] > max_wait_ms)
        return above >= self.min_above and self.slope(pts) > self.recover

    def sample(self, now: float, backlog_ms: float, max_wait_ms: float) -> bool:
        """Add a 1 s sample; True when the warning should be shown now."""
        self._hist.append((now, backlog_ms))
        if backlog_ms <= max_wait_ms:
            self.active = False
        if not self.behind(max_wait_ms):
            return False
        return self._fire(now)

    def force(self, now: float) -> bool:
        """The diarizer skipped ahead: warn now (unless warned within the cooldown)."""
        return self._fire(now)

    def _fire(self, now: float) -> bool:
        self.active = True
        if self._last_fire is not None and now - self._last_fire < self.cooldown:
            return False
        self._last_fire = now
        self.fired += 1
        return True
