"""Run the streaming diarizer in its own process.

Why: sherpa-onnx (speech model) bundles its own ONNX Runtime build, and the diarizer uses the
`onnxruntime-gpu` wheel. Two ONNX Runtime CUDA providers cannot live in one process: whichever loads
second crashes it (segfault / abseil "Hash table size overflow"; measured 2026-12-01 on the laptop).
A worker process costs one extra CUDA context (a few hundred MB) and also means a diarizer crash
cannot take the captions down with it.

`SubprocessDiarizer` has the same interface as `StreamingSortformer` (feed / flush / reset,
max_speakers, frame_s, latency_s, step_ms); each call is a synchronous request over a pipe
(audio in, a few small DiarFrames out), so the engine's diarizer thread is unchanged.
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import traceback

import numpy as np

from lcf.interfaces import DiarFrames

log = logging.getLogger(__name__)


def _serve(conn, settings) -> None:
    try:
        from lcf import cuda_libs
        if settings.diar.provider == "cuda":
            cuda_libs.preload(settings.runtime.cuda_lib_dirs)
        from lcf.diar.sortformer import build_from_settings
        d = build_from_settings(settings)
        conn.send(("ready", {"max_speakers": d.max_speakers, "frame_s": d.frame_s,
                             "latency_s": d.latency_s, "provider_in_use": d.provider_in_use}))
    except Exception:
        conn.send(("error", traceback.format_exc()))
        return
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        op = msg[0]
        try:
            n0 = len(d.step_ms)
            if op == "feed":
                out = d.feed(msg[1], msg[2])
            elif op == "flush":
                out = d.flush()
            elif op == "reset":
                d.reset()
                out = []
            elif op == "close":
                conn.send(("ok", [], []))
                return
            else:
                raise ValueError(f"unknown op {op!r}")
            conn.send(("ok", out, d.step_ms[n0:] if len(d.step_ms) >= n0 else d.step_ms[-1:]))
        except Exception:
            conn.send(("error", traceback.format_exc()))


class SubprocessDiarizer:
    def __init__(self, settings, start_timeout_s: float = 120.0) -> None:
        ctx = mp.get_context("spawn")          # fresh interpreter: no sherpa / CUDA state inherited
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_serve, args=(child, settings), name="lcf-diar", daemon=True)
        self._proc.start()
        child.close()
        if not self._conn.poll(start_timeout_s):
            self.close()
            raise RuntimeError("diarizer worker did not start in time")
        kind, meta = self._conn.recv()
        if kind != "ready":
            self.close()
            raise RuntimeError(f"diarizer worker failed to start:\n{meta}")
        self.max_speakers: int = meta["max_speakers"]
        self.frame_s: float = meta["frame_s"]
        self.latency_s: float = meta["latency_s"]
        self.provider_in_use: str = meta["provider_in_use"] + " (worker process)"
        self.step_ms: list[float] = []

    @property
    def pid(self) -> int | None:
        return self._proc.pid

    def _call(self, *msg) -> list[DiarFrames]:
        try:
            self._conn.send(msg)
            reply = self._conn.recv()
        except (EOFError, OSError, BrokenPipeError) as e:
            raise RuntimeError(f"diarizer worker died (exit code {self._proc.exitcode})") from e
        if reply[0] == "error":
            raise RuntimeError(f"diarizer worker error:\n{reply[1]}")
        _, frames, step_ms = reply
        self.step_ms.extend(step_ms)
        if len(self.step_ms) > 20000:      # bounded; a 2 h session fits (reports use all)
            self.step_ms = self.step_ms[-10000:]
        return frames

    def feed(self, samples: np.ndarray, start_time: float = 0.0) -> list[DiarFrames]:
        return self._call("feed", np.ascontiguousarray(samples, dtype=np.float32), start_time)

    def flush(self) -> list[DiarFrames]:
        return self._call("flush")

    def reset(self) -> None:
        self._call("reset")

    def close(self) -> None:
        try:
            if self._proc.is_alive():
                try:
                    self._conn.send(("close",))
                    self._conn.poll(5) and self._conn.recv()
                except (OSError, EOFError):
                    pass
                self._proc.join(5)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(2)
        finally:
            self._conn.close()

    def __del__(self) -> None:          # best effort; the engine calls close() explicitly
        try:
            if self._proc.is_alive():
                self._proc.terminate()
        except Exception:
            pass
