"""The swappable "plugs" of the system. Every concrete component implements one of these.

Keeping these small and stable is what lets us add a new language model, a new capture backend
(Windows/macOS), or a new caption display without touching the rest of the engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Protocol, runtime_checkable

import numpy as np

from lcf.events import Activity, Commit, Relabel, Status, Tentative

Channel = Literal["remote", "local"]   # remote = the video/call audio, local = the user's microphone


# ---------------------------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------------------------
@dataclass(slots=True)
class AudioBlock:
    samples: np.ndarray            # float32 mono, 16 kHz
    arrival_ns: int                # time.monotonic_ns() when the block arrived


@runtime_checkable
class AudioVideoSource(Protocol):
    """A live feed (file replay, stream URL, app loopback, mic, browser tab...)."""
    stream_id: str
    channel: Channel
    label: str                     # human readable, e.g. "firefox: YouTube"
    realtime: bool                 # False only for max-speed file replay

    def start(self, on_block: Callable[[AudioBlock], None],
              on_state: Callable[[str, str], None]) -> None: ...
    def stop(self) -> None: ...
    @property
    def finished(self) -> bool: ...


# ---------------------------------------------------------------------------------------------
# Voice activity
# ---------------------------------------------------------------------------------------------
@dataclass(slots=True)
class VadDecision:
    """Result of feeding one VAD frame."""
    is_speech: bool                     # gate state after this frame
    started_at: int | None = None       # abs sample where speech (incl. pre-roll) began, on open
    ended_at: int | None = None         # abs sample where speech ended, on close
    prob: float = 0.0
    too_short: bool = False             # on close: the burst was shorter than min_speech (a blip)


@runtime_checkable
class VADGate(Protocol):
    frame_samples: int
    def process(self, frame: np.ndarray, frame_start: int) -> VadDecision: ...
    def reset(self) -> None: ...


# ---------------------------------------------------------------------------------------------
# Speech-to-text
# ---------------------------------------------------------------------------------------------
@dataclass(slots=True)
class AsrWord:
    w: str
    t0: float                      # session seconds
    t1: float


@dataclass(slots=True)
class AsrUpdate:
    words: list[AsrWord]           # all words of the current utterance so far (stable + unstable)
    n_stable: int                  # words[:n_stable] will never change again
    final: bool = False            # utterance finished; every word is stable


class ASRSession(Protocol):
    """One utterance being decoded."""
    def accept(self, samples: np.ndarray) -> None: ...
    def decode(self) -> AsrUpdate | None: ...
    def finish(self) -> AsrUpdate: ...
    @property
    def duration_s(self) -> float: ...


@runtime_checkable
class StreamingASREngine(Protocol):
    name: str
    languages: list[str]
    chunk_s: float

    def new_session(self, t_start: float, hotwords: list[str] | None = None) -> ASRSession: ...


# ---------------------------------------------------------------------------------------------
# Who-spoke-when
# ---------------------------------------------------------------------------------------------
@dataclass(slots=True)
class DiarFrames:
    """Per-frame speaker activity probabilities for a contiguous span of the stream."""
    t0: float                      # session seconds of frame 0
    frame_s: float                 # frame length (0.08 s for Sortformer)
    probs: np.ndarray              # [T, S] float32 in 0..1, speakers in arrival order
    start_sample: int = 0          # stream sample index of frame 0 (engine maps it to session time)
    spk_base: int = 0              # speaker index of column 0: the engine moves to fresh labels after a
                                   # diarizer reset (G2b amendment 6), so a label never joins two epochs


@runtime_checkable
class StreamingDiarizer(Protocol):
    max_speakers: int
    frame_s: float
    latency_s: float               # audio needed beyond a frame before that frame is emitted

    def feed(self, samples: np.ndarray, start_time: float) -> list[DiarFrames]: ...
    def reset(self) -> None: ...


# ---------------------------------------------------------------------------------------------
# Speaker profiles (Milestone 4) and output sinks
# ---------------------------------------------------------------------------------------------
@dataclass
class SpeakerProfile:
    profile_id: str
    name: str
    centroid: np.ndarray | None          # unit voice fingerprint; None until enough clean speech
    n_updates: int = 0
    meta: dict = field(default_factory=dict)


class SpeakerProfileStore(Protocol):
    def match(self, embedding: np.ndarray, exclude: set[str] | None = None
              ) -> tuple[SpeakerProfile | None, float, float]: ...   # best, score, runner-up score
    def create(self, name: str, embedding: np.ndarray | None = None) -> SpeakerProfile: ...
    def update(self, profile_id: str, embedding: np.ndarray) -> None: ...
    def rename(self, profile_id: str, name: str) -> None: ...
    def forget(self, profile_id: str) -> bool: ...


CaptionEvent = Activity | Tentative | Commit | Relabel | Status


@runtime_checkable
class CaptionEventSink(Protocol):
    def emit(self, event: CaptionEvent) -> None: ...
    def close(self) -> None: ...
