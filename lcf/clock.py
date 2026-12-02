"""One shared monotonic clock, plus a per-stream map from sample index -> session time.

Every audio block is stamped with ``time.monotonic_ns()`` when it arrives. Inside a stream, time is
normally derived from the sample count (smooth and exact), but sound devices tick at slightly
different rates and sources can pause, so the derived timeline is re-anchored to the arrival clock
whenever the two disagree by more than ``max_drift_s``.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass


def now_ns() -> int:
    return time.monotonic_ns()


class SessionClock:
    """Session time = seconds since the engine started (monotonic)."""

    def __init__(self, start_ns: int | None = None) -> None:
        self.start_ns = now_ns() if start_ns is None else start_ns

    def seconds(self, ns: int | None = None) -> float:
        return ((now_ns() if ns is None else ns) - self.start_ns) / 1e9


@dataclass
class Anchor:
    sample: int
    time_s: float


class StreamTimeline:
    """Maps a stream's absolute sample index to session seconds.

    realtime=False (file replay at max speed): time is purely sample-count based.
    realtime=True: arrival stamps are used to detect drift / gaps and re-anchor.

    Arrival stamps are only ever *late* (pipes and buffers add jitter, never negative delay), so the
    true offset between the timelines is estimated as the *minimum* error over a sliding window.
    """

    GAP_THRESHOLD_S = 0.25   # a sustained jump this large = the source paused; re-anchor quickly
    GAP_CONFIRM_S = 0.5

    def __init__(self, session: SessionClock, sample_rate: int = 16000, max_drift_s: float = 0.02,
                 window_s: float = 5.0, realtime: bool = True, max_anchors: int = 4096) -> None:
        self.session = session
        self.sr = sample_rate
        self.max_drift_s = max_drift_s
        self.window_s = window_s
        self.realtime = realtime
        self._anchors: deque[Anchor] = deque(maxlen=max_anchors)
        self._errs: deque[tuple[float, float]] = deque()  # (arrival session time, error)
        self._lock = threading.Lock()
        self.reanchors = 0
        self.gaps = 0
        self.last_error_s = 0.0
        self.max_abs_residual_s = 0.0  # worst |error| right after anchoring decisions (for reports)
        if not realtime:
            self._anchors.append(Anchor(0, 0.0))

    def time_of(self, sample: int) -> float:
        with self._lock:
            return self._time_of_locked(sample)

    def _time_of_locked(self, sample: int) -> float:
        if not self._anchors:
            return 0.0
        a = self._anchors[-1]
        if sample < a.sample:
            # rare: looking up history from before the latest anchor
            for cand in reversed(self._anchors):
                if cand.sample <= sample:
                    a = cand
                    break
            else:
                a = self._anchors[0]
        return a.time_s + (sample - a.sample) / self.sr

    def sample_of(self, t: float) -> int:
        """Inverse of time_of: the stream sample at session time t."""
        with self._lock:
            if not self._anchors:
                return 0
            a = self._anchors[0]
            for cand in reversed(self._anchors):
                if cand.time_s <= t:
                    a = cand
                    break
            return int(round(a.sample + (t - a.time_s) * self.sr))

    def on_block(self, start_sample: int, n: int, arrival_ns: int) -> float:
        """Register a block that arrived at ``arrival_ns``; returns its start time (session s)."""
        with self._lock:
            if not self.realtime:
                return self._time_of_locked(start_sample)
            t_arr = self.session.seconds(arrival_ns)
            measured = t_arr - n / self.sr
            if not self._anchors:
                self._anchors.append(Anchor(start_sample, measured))
                return measured
            predicted = self._time_of_locked(start_sample)
            err = measured - predicted
            self.last_error_s = err
            self._errs.append((t_arr, err))
            while self._errs and t_arr - self._errs[0][0] > self.window_s:
                self._errs.popleft()

            # 1) quick path: sustained large positive jump -> source paused / gap
            recent = [e for (t, e) in self._errs if t_arr - t <= self.GAP_CONFIRM_S]
            span = t_arr - self._errs[0][0] if self._errs else 0.0
            if recent and span >= self.GAP_CONFIRM_S and min(recent) > self.GAP_THRESHOLD_S:
                self._reanchor(start_sample, predicted + min(recent))
                # pre-gap errors describe the old timeline; drop them or they'd pull us back
                self._errs = deque((t, e) for t, e in self._errs if t_arr - t <= self.GAP_CONFIRM_S)
                self.gaps += 1
                return self._time_of_locked(start_sample)

            # 2) slow path: clock drift, estimated over the full window
            if span >= self.window_s * 0.5:
                floor = min(e for _, e in self._errs)
                if abs(floor) > self.max_drift_s:
                    self._reanchor(start_sample, predicted + floor)
                    self.reanchors += 1
                else:
                    self.max_abs_residual_s = max(self.max_abs_residual_s, abs(floor))
            return self._time_of_locked(start_sample)

    def _reanchor(self, sample: int, time_s: float) -> None:
        shift = time_s - self._time_of_locked(sample)
        self._anchors.append(Anchor(sample, time_s))
        self._errs = deque((t, e - shift) for t, e in self._errs)
