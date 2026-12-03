"""Capture helper programs for Windows and macOS (and the PortAudio microphone).

Each helper runs as its own process (`python -m lcf.sources.helpers.<name>`) and writes raw 16 kHz
mono float32 PCM to stdout, exactly like `pw-record` on Linux, so the engine side is the same
`SubprocessPCMSource` everywhere and a stuck audio API can never freeze the engine.

Shared pieces: a streaming resampler (any rate / channel count -> 16 kHz mono) and a writer that
keeps the stream continuous (pads silence when the app plays nothing, like PipeWire does).
"""
from __future__ import annotations

import sys
import time

import numpy as np

OUT_RATE = 16000


class Resampler:
    """Streaming any-rate -> 16 kHz mono: downmix, low-pass FIR, then linear interpolation on the
    filtered signal. Good enough for speech recognition (the band above 7 kHz is discarded)."""

    def __init__(self, in_rate: int, channels: int = 1, out_rate: int = OUT_RATE, taps: int | None = None) -> None:
        self.in_rate, self.channels, self.out_rate = int(in_rate), int(channels), out_rate
        self.step = self.in_rate / out_rate             # input samples per output sample
        self.passthrough = self.in_rate == out_rate
        taps = taps or max(31, int(16 * self.step) | 1)  # steeper for bigger rate ratios
        cutoff = 0.45 * out_rate / self.in_rate         # normalised to the input rate (0..0.5)
        n = np.arange(taps) - (taps - 1) / 2
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(taps)
        self.h = (h / h.sum()).astype(np.float32)
        self._hist = np.zeros(taps - 1, np.float32)     # filter state
        self._buf = np.zeros(0, np.float32)             # filtered, not yet consumed
        self._pos = 0.0                                 # next output position within _buf

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if x.ndim == 2:
            x = x.mean(axis=1)
        elif self.channels > 1:
            x = x.reshape(-1, self.channels).mean(axis=1)
        if self.passthrough:
            return x
        y = np.convolve(np.concatenate([self._hist, x]), self.h, mode="valid").astype(np.float32)
        self._hist = np.concatenate([self._hist, x])[-(self.h.size - 1):]
        buf = np.concatenate([self._buf, y])
        if buf.size < 2:
            self._buf = buf
            return np.zeros(0, np.float32)
        idx = np.arange(self._pos, buf.size - 1, self.step)
        out = np.interp(idx, np.arange(buf.size), buf).astype(np.float32)
        nxt = self._pos + idx.size * self.step
        keep = int(nxt)
        self._buf, self._pos = buf[keep:], nxt - keep
        return out


class PcmWriter:
    """Writes 16 kHz mono float32 to stdout. `pad()` adds silence when the source has delivered
    less than real time (an app that stops playing sends nothing), so the timeline keeps moving."""

    def __init__(self, stream=None, max_gap_s: float = 0.1) -> None:
        self.out = stream or sys.stdout.buffer
        self.t0 = time.monotonic()
        self.written = 0
        self.max_gap = int(max_gap_s * OUT_RATE)

    def write(self, x: np.ndarray) -> None:
        if x.size:
            self.out.write(np.ascontiguousarray(x, np.float32).tobytes())
            self.out.flush()
            self.written += x.size

    def pad(self) -> None:
        due = int((time.monotonic() - self.t0) * OUT_RATE)
        if due - self.written > self.max_gap:
            self.write(np.zeros(due - self.written - self.max_gap // 2, np.float32))
