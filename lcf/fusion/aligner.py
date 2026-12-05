"""Who said this word? Combine a word's [t0, t1] with the diarizer's per-frame speaker probabilities.

Score for speaker s = (1/word_duration) * sum over frames of overlap(frame, word) * p_frame[s]
i.e. the time-weighted average probability that s was talking during the word (a soft IoU).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from lcf.interfaces import DiarFrames

MIN_ACTIVE = 0.2        # a speaker with a lower average probability during the word isn't "talking"
WIDEN_S = 0.4           # if nobody is active during the word, look this far around it


@dataclass(slots=True)
class WordSpeaker:
    speaker: int | None     # diarizer speaker index (arrival order) or None if unknown
    conf: float             # share of the evidence held by the chosen speaker (0..1)
    overlap: bool           # two or more speakers active during the word


class SpeakerTimeline:
    """Bounded store of diarizer frames in session time."""

    def __init__(self, max_speakers: int = 4, keep_s: float = 120.0) -> None:
        self.n_spk = max_speakers
        self.n_cols = max_speakers                  # grows when speaker indices move on (resets)
        self.keep_s = keep_s
        self._chunks: deque[tuple[float, float, np.ndarray]] = deque()  # (t0, frame_s, probs[T,S])
        self.covered_until = float("-inf")

    def add(self, frames: DiarFrames) -> None:
        if frames.probs.shape[0] == 0:
            return
        probs = frames.probs
        if probs.shape[1] < self.n_spk:
            probs = np.pad(probs, ((0, 0), (0, self.n_spk - probs.shape[1])))
        probs = probs[:, :self.n_spk]
        base = getattr(frames, "spk_base", 0)
        if base:                                    # after a diarizer reset: fresh speaker indices
            probs = np.pad(probs, ((0, 0), (base, 0)))
        self.n_cols = max(self.n_cols, probs.shape[1])
        self._chunks.append((frames.t0, frames.frame_s, probs))
        self.covered_until = max(self.covered_until, frames.t0 + probs.shape[0] * frames.frame_s)
        while self._chunks and self._chunks[0][0] + self._chunks[0][2].shape[0] * self._chunks[0][1] \
                < self.covered_until - self.keep_s:
            self._chunks.popleft()

    def scores(self, t0: float, t1: float) -> tuple[np.ndarray, float]:
        """Time-weighted mean probability per speaker over [t0, t1], and the covered duration."""
        acc = np.zeros(self.n_cols, dtype=np.float64)
        covered = 0.0
        for c0, fs, probs in self._chunks:
            c1 = c0 + probs.shape[0] * fs
            if c1 <= t0 or c0 >= t1:
                continue
            i0 = max(0, int((t0 - c0) // fs))
            i1 = min(probs.shape[0], int(np.ceil((t1 - c0) / fs)))
            for i in range(i0, i1):
                f0 = c0 + i * fs
                ov = min(t1, f0 + fs) - max(t0, f0)
                if ov > 0:
                    acc[:probs.shape[1]] += ov * probs[i]
                    covered += ov
        dur = max(t1 - t0, 1e-6)
        return acc / dur, covered

    def word_speaker(self, t0: float, t1: float) -> WordSpeaker:
        sc, covered = self.scores(t0, t1)
        if covered <= 0 or sc.max() < MIN_ACTIVE:
            sc2, cov2 = self.scores(t0 - WIDEN_S, t1 + WIDEN_S)
            if cov2 > 0 and sc2.max() >= MIN_ACTIVE / 2:
                sc = sc2
            else:
                return WordSpeaker(None, 0.0, False)
        best = int(np.argmax(sc))
        total = float(sc.sum())
        conf = float(sc[best] / total) if total > 0 else 0.0
        overlap = int((sc >= 0.5).sum()) >= 2
        return WordSpeaker(best, conf, overlap)


def speaker_label(index: int | None) -> str:
    return "SPEAKER_??" if index is None else f"SPEAKER_{index + 1:02d}"
