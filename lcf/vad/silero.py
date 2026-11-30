"""Silero VAD (ONNX, CPU only -> 0 GPU memory) wrapped as a speech gate with pre-roll and hangover.

Gate behaviour:
* opens as soon as one 32 ms frame has speech probability >= threshold_on (low latency); the
  reported start includes `preroll_ms` of earlier audio so the first syllable is not clipped;
* stays open while probability >= threshold_off, and closes after `hangover_ms` below it;
* bursts shorter than `min_speech_ms` are flagged `too_short` so callers can discard them.
"""
from __future__ import annotations

import numpy as np
import onnxruntime as ort

from lcf.interfaces import VadDecision

SR = 16000


class SileroVAD:
    frame_samples = 512  # 32 ms at 16 kHz (what the model expects)

    def __init__(self, model_path: str, threshold_on: float = 0.5, threshold_off: float = 0.35,
                 preroll_ms: int = 200, hangover_ms: int = 300, min_speech_ms: int = 120) -> None:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self._sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        names = {i.name for i in self._sess.get_inputs()}
        self._v5 = "state" in names          # Silero v5 uses a single state tensor + sr input
        self.on, self.off = threshold_on, threshold_off
        self.preroll = SR * preroll_ms // 1000
        self.hangover = SR * hangover_ms // 1000
        self.min_speech = SR * min_speech_ms // 1000
        self.reset()

    def reset(self) -> None:
        if self._v5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
        else:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)
        self.in_speech = False
        self._start = 0
        self._silence_run = 0

    def prob(self, frame: np.ndarray) -> float:
        x = frame.astype(np.float32, copy=False).reshape(1, -1)
        if self._v5:
            out, self._state = self._sess.run(None, {"input": x, "state": self._state,
                                                     "sr": np.array(SR, dtype=np.int64)})
        else:
            out, self._h, self._c = self._sess.run(None, {"x": x, "h": self._h, "c": self._c})
        return float(np.asarray(out).reshape(-1)[0])

    def process(self, frame: np.ndarray, frame_start: int) -> VadDecision:
        if frame.shape[0] != self.frame_samples:
            raise ValueError(f"VAD frames must be {self.frame_samples} samples")
        p = self.prob(frame)
        frame_end = frame_start + self.frame_samples
        if not self.in_speech:
            if p >= self.on:
                self.in_speech = True
                self._silence_run = 0
                self._start = max(0, frame_start - self.preroll)
                return VadDecision(True, started_at=self._start, prob=p)
            return VadDecision(False, prob=p)
        # in speech
        if p < self.off:
            self._silence_run += self.frame_samples
            if self._silence_run >= self.hangover:
                self.in_speech = False
                end = frame_end - self._silence_run
                short = (end - self._start - self.preroll) < self.min_speech
                self._silence_run = 0
                return VadDecision(False, ended_at=end, prob=p, too_short=short)
        else:
            self._silence_run = 0
        return VadDecision(True, prob=p)
