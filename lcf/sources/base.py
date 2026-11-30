"""Shared machinery: run a helper process (ffmpeg / pw-record) that writes raw 16 kHz mono float32
PCM to stdout, and turn its output into fixed-size AudioBlocks stamped on arrival.

Running capture in a child process means a stuck device or network stream can never freeze the
engine; the reader thread only ever blocks on a pipe.
"""
from __future__ import annotations

import logging
import subprocess
import threading
import time
from typing import Callable

import numpy as np

from lcf.clock import now_ns
from lcf.interfaces import AudioBlock, Channel

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 4


class SubprocessPCMSource:
    """Base class. Subclasses implement ``command()`` and may override pacing / restart policy."""

    restart_on_exit = False          # live sources reconnect, files end
    restart_delay_s = 2.0

    def __init__(self, stream_id: str, channel: Channel, label: str, block_ms: int = 20,
                 pace: float = 0.0, realtime: bool = True) -> None:
        self.stream_id = stream_id
        self.channel = channel
        self.label = label
        self.realtime = realtime
        self.block_samples = SAMPLE_RATE * block_ms // 1000
        self.pace = pace                 # >0: emit at `pace` x real time (file replay); 0: as read
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._finished = threading.Event()
        self.samples_out = 0
        self.blocks_out = 0
        self.max_pacing_lag_s = 0.0      # how late (worst case) paced blocks were emitted
        self.stderr_tail: list[str] = []

    # subclasses -------------------------------------------------------------------------------
    def command(self) -> list[str]:
        raise NotImplementedError

    def should_restart(self) -> bool:
        return self.restart_on_exit and not self._stop.is_set()

    # API --------------------------------------------------------------------------------------
    @property
    def finished(self) -> bool:
        return self._finished.is_set()

    def start(self, on_block: Callable[[AudioBlock], None],
              on_state: Callable[[str, str], None] = lambda s, d: None) -> None:
        self._thread = threading.Thread(target=self._run, args=(on_block, on_state),
                                        name=f"src-{self.stream_id}", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        p = self._proc
        if p and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=3)

    # internals --------------------------------------------------------------------------------
    def _spawn(self) -> subprocess.Popen:
        cmd = self.command()
        log.info("[%s] starting: %s", self.stream_id, " ".join(cmd))
        return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, bufsize=0)

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        assert proc.stderr is not None
        for line in iter(proc.stderr.readline, b""):
            s = line.decode(errors="replace").rstrip()
            if s:
                self.stderr_tail = (self.stderr_tail + [s])[-20:]

    def _run(self, on_block: Callable[[AudioBlock], None],
             on_state: Callable[[str, str], None]) -> None:
        nbytes = self.block_samples * BYTES_PER_SAMPLE
        try:
            while not self._stop.is_set():
                try:
                    proc = self._proc = self._spawn()
                except OSError as e:
                    on_state("detached", f"cannot start capture: {e}")
                    if not self.should_restart():
                        break
                    time.sleep(self.restart_delay_s)
                    continue
                threading.Thread(target=self._drain_stderr, args=(proc,), daemon=True).start()
                on_state("attached", self.label)
                t_start: float | None = None      # pacing schedule starts at the first block
                emitted_s = 0.0
                assert proc.stdout is not None
                buf = bytearray()
                while not self._stop.is_set():
                    chunk = proc.stdout.read(nbytes - len(buf))
                    if not chunk:
                        break
                    buf += chunk
                    if len(buf) < nbytes:
                        continue
                    samples = np.frombuffer(bytes(buf), dtype="<f4").copy()
                    buf.clear()
                    if self.pace > 0:
                        if t_start is None:
                            t_start = time.monotonic()
                        due = t_start + emitted_s / self.pace
                        delay = due - time.monotonic()
                        if delay > 0:
                            self._stop.wait(delay)
                        else:
                            self.max_pacing_lag_s = max(self.max_pacing_lag_s, -delay)
                    on_block(AudioBlock(samples, now_ns()))
                    emitted_s += self.block_samples / SAMPLE_RATE
                    self.samples_out += samples.shape[0]
                    self.blocks_out += 1
                if buf and not self._stop.is_set():   # flush a final partial block (files)
                    pad = (-len(buf)) % BYTES_PER_SAMPLE
                    samples = np.frombuffer(bytes(buf) + b"\0" * pad, dtype="<f4").copy()
                    on_block(AudioBlock(samples, now_ns()))
                    self.samples_out += samples.shape[0]
                rc = proc.wait()
                if self._stop.is_set():
                    break
                detail = f"capture process exited ({rc})"
                if rc and self.stderr_tail:
                    detail += ": " + self.stderr_tail[-1]
                if not self.should_restart():
                    on_state("stopped", detail)
                    self._reported_stop = True
                    break
                on_state("detached", detail + "; retrying")
                self._stop.wait(self.restart_delay_s)
        finally:
            self._finished.set()
            if not getattr(self, "_reported_stop", False):
                on_state("stopped", "source stopped")
