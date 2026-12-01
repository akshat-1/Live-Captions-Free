"""The captioning engine: sources -> ring buffers -> (VAD+ASR thread, diarizer thread) -> fusion -> sinks.

Threads
* one reader thread per source (inside SubprocessPCMSource): stamps blocks, writes the ring buffer;
* ASR thread: for every stream, runs the voice gate and feeds speech to the streaming recognizer;
* diarizer thread: for every remote stream, feeds *all* audio to the streaming diarizer;
* main thread: fusion + sinks + status (never blocked by inference).
Every queue is bounded; ring buffers drop oldest. Nothing grows with session length.
"""
from __future__ import annotations

import logging
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from lcf import cuda_libs
from lcf.clock import SessionClock, StreamTimeline
from lcf.config import Settings
from lcf.events import Status
from lcf.fusion.state import Fusion
from lcf.interfaces import AsrUpdate, AudioBlock, AudioVideoSource, CaptionEventSink, DiarFrames
from lcf.ringbuf import RingBuffer

log = logging.getLogger(__name__)
SR = 16000


@dataclass
class StreamState:
    source: AudioVideoSource
    ring: RingBuffer
    timeline: StreamTimeline
    vad: object
    local: bool
    asr_cursor: int = 0
    diar_cursor: int = 0
    diar_base: int = 0                 # ring index of the diarizer's sample 0
    diar: object | None = None
    session: object | None = None      # current ASR utterance session
    utt_id: str | None = None
    utt_n: int = 0
    state: str = "starting"
    state_detail: str = ""
    blocks_in: int = 0
    dropped_samples: int = 0
    asr_done: bool = False
    diar_done: bool = False
    speech_onsets: list[float] = field(default_factory=list)   # VAD gate-open times (for reports)


class ResourceMonitor(threading.Thread):
    """Samples our process' GPU memory (nvidia-smi) and RSS every `period` seconds."""

    def __init__(self, period: float = 1.0) -> None:
        super().__init__(name="resmon", daemon=True)
        self.period = period
        self.pid = os.getpid()
        self.pids: set[int] = {self.pid}         # + helper processes (diarizer worker)
        self.vram_mb = 0.0
        self.peak_vram_mb = 0.0
        self.rss_mb = 0.0
        self.peak_rss_mb = 0.0
        self.samples: list[tuple[float, float, float]] = []  # (t, rss, vram)
        self._stop = threading.Event()

    def run(self) -> None:
        t0 = time.monotonic()
        while not self._stop.is_set():
            self.rss_mb = rss_mb() + sum(rss_mb(p) for p in self.pids if p != self.pid)
            try:
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                      "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=5).stdout
                v = sum(float(l.split(",")[1]) for l in out.strip().splitlines()
                        if l.strip() and int(l.split(",")[0]) in self.pids)
                self.vram_mb = v
            except Exception:
                pass
            self.peak_vram_mb = max(self.peak_vram_mb, self.vram_mb)
            self.peak_rss_mb = max(self.peak_rss_mb, self.rss_mb)
            self.samples.append((time.monotonic() - t0, self.rss_mb, self.vram_mb))
            if len(self.samples) > 20000:
                self.samples = self.samples[::2]
            self._stop.wait(self.period)

    def stop(self) -> None:
        self._stop.set()


def rss_mb(pid: int | None = None) -> float:
    try:
        with open(f"/proc/{pid or 'self'}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


# Measured GPU memory per model (docs/results.md, 2026-12-01), with a little headroom.
ASR_GPU_MB = 2500
DIAR_GPU_MB = 700


def gpu_free_mb() -> tuple[float, list[str]] | None:
    """(free MB on GPU 0, names of other GPU processes) or None if nvidia-smi is unavailable."""
    try:
        free = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5).stdout.split()
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5).stdout
        users = []
        for line in apps.strip().splitlines():
            pid, name, mb = [x.strip() for x in line.split(",")]
            if int(pid) != os.getpid() and float(mb) >= 100:
                users.append(f"{os.path.basename(name)} (pid {pid}, {float(mb):.0f} MB)")
        return float(free[0]), users
    except Exception:
        return None


def fit_to_gpu(settings: Settings, notices: list[str]) -> Settings:
    """Move models to the CPU if the GPU does not have room for them (another app may be using it),
    instead of failing deep inside ONNX Runtime with an allocation error."""
    want_asr = settings.asr.provider == "cuda"
    want_diar = settings.diar.enabled and settings.diar.provider == "cuda"
    if not (want_asr or want_diar):
        return settings
    info = gpu_free_mb()
    if info is None:
        return settings
    free, users = info
    need = ASR_GPU_MB * want_asr + DIAR_GPU_MB * want_diar
    if free >= need:
        return settings
    s = settings.model_copy(deep=True)
    moved = []
    if want_asr and free < ASR_GPU_MB:
        s.asr.provider = "cpu"
        s.asr.num_threads = max(s.asr.num_threads, 4)
        moved.append("speech model")
        free_left = free
    else:
        free_left = free - ASR_GPU_MB * want_asr
    if want_diar and free_left < DIAR_GPU_MB:
        s.diar.provider = "cpu"
        moved.append("diarizer")
    who = f" Using the GPU: {', '.join(users)}." if users else ""
    lag = " Captions may lag behind on the CPU." if "speech model" in moved else ""
    notices.append(f"only {free:.0f} MB GPU memory free (need ~{need} MB): running the {' and '.join(moved)} "
                   f"on the CPU.{who}{lag} Free the GPU and restart for full speed.")
    log.warning(notices[-1])
    return s


def _short(e: Exception) -> str:
    msg = str(e).strip().splitlines()
    tail = [m for m in msg if m.strip()]
    text = tail[-1] if tail else type(e).__name__
    return "out of GPU memory" if "allocate" in text.lower() or "memory" in text.lower() else text[:120]


class Engine:
    def __init__(self, settings: Settings, sources: list[AudioVideoSource],
                 sinks: list[CaptionEventSink], asr=None, diar_factory: Callable | None = None,
                 vad_factory: Callable | None = None) -> None:
        self.s = settings
        self.clock = SessionClock()
        self.sinks = sinks
        self._stop = threading.Event()
        self._events: queue.Queue = queue.Queue(maxsize=2000)
        self.monitor = ResourceMonitor()
        self.errors: list[str] = []

        self.notices: list[str] = []         # device fallbacks etc., shown to the user by the CLI
        cuda_libs.preload(settings.runtime.cuda_lib_dirs)
        if asr is None:
            settings = self.s = fit_to_gpu(settings, self.notices)
            asr = self._build_asr(settings)
        self.asr = asr
        if vad_factory is None:
            from lcf.vad.silero import SileroVAD
            vpath = str(settings.runtime.models_path / settings.models["vad"]["silero"]["file"])
            v = settings.vad
            vad_factory = lambda: SileroVAD(vpath, v.threshold_on, v.threshold_off, v.preroll_ms,  # noqa: E731
                                            v.hangover_ms, v.min_speech_ms)
        if diar_factory is None and settings.diar.enabled:
            mode = settings.diar.process
            if mode == "separate" or (mode == "auto" and settings.diar.provider == "cuda"):
                diar_factory = lambda: self._build_gpu_diar(settings)  # noqa: E731
            else:
                from lcf.diar.sortformer import build_from_settings as build_diar
                diar_factory = lambda: build_diar(settings)  # noqa: E731

        self.streams: dict[str, StreamState] = {}
        cap = int(settings.audio.ring_seconds * SR)
        for src in sources:
            local = src.channel == "local"
            st = StreamState(
                source=src, ring=RingBuffer(cap),
                timeline=StreamTimeline(self.clock, SR, settings.audio.max_drift_ms / 1000,
                                        settings.audio.drift_window_s, realtime=src.realtime),
                vad=vad_factory(), local=local,
                diar=diar_factory() if (diar_factory and not local) else None,
            )
            st.diar_done = st.diar is None
            self.streams[src.stream_id] = st
        for st in self.streams.values():       # count diarizer worker processes in VRAM / RAM
            if getattr(st.diar, "pid", None):
                self.monitor.pids.add(st.diar.pid)
        max_spk = max([getattr(st.diar, "max_speakers", 4) for st in self.streams.values()
                       if st.diar is not None] or [settings.diar.max_speakers])
        self.fusion = Fusion(settings.fusion, max_spk, self._to_sinks, self.clock.seconds)
        for sid, st in self.streams.items():   # register streams up front with their timing mode
            self.fusion.stream(sid, local=st.local, allow_guess=st.source.realtime)

    # ---- capture callbacks (source threads) ------------------------------------------------
    def _build_asr(self, settings: Settings):
        from lcf.asr.sherpa_transducer import build_from_settings as build_asr
        try:
            return build_asr(settings)
        except RuntimeError as e:
            if settings.asr.provider != "cuda":
                raise
            self.notices.append(f"speech model could not load on the GPU ({_short(e)}); using the CPU "
                                f"instead - captions may lag. Free GPU memory and restart for real time.")
            settings.asr.provider = "cpu"
            settings.asr.num_threads = max(settings.asr.num_threads, 4)
            return build_asr(settings)

    def _build_gpu_diar(self, settings: Settings):
        from lcf.diar.worker import SubprocessDiarizer
        try:
            return SubprocessDiarizer(settings)
        except RuntimeError as e:
            from lcf.diar.sortformer import build_from_settings as build_diar
            self.notices.append(f"diarizer could not start on the GPU ({_short(e)}); using the CPU.")
            settings.diar.provider = "cpu"
            return build_diar(settings)

    def _on_block(self, st: StreamState, b: AudioBlock) -> None:
        if not st.source.realtime:
            # max-speed replay: wait for the slowest reader instead of overwriting unread audio
            limit = st.ring.capacity - b.samples.shape[0] - SR
            while not self._stop.is_set():
                slowest = st.asr_cursor if st.diar is None or st.diar_done else min(st.asr_cursor, st.diar_cursor)
                if st.ring.end - slowest <= limit:
                    break
                time.sleep(0.005)
        start = st.ring.write(b.samples)
        st.timeline.on_block(start, b.samples.shape[0], b.arrival_ns)
        st.blocks_in += 1

    def _on_state(self, st: StreamState, state: str, detail: str) -> None:
        st.state, st.state_detail = state, detail
        log.info("[%s] %s: %s", st.source.stream_id, state, detail)
        self._put(("state", st.source.stream_id))

    def _put(self, item) -> None:
        try:
            self._events.put(item, timeout=1.0)
        except queue.Full:
            log.warning("event queue full; dropping %s", item[0])

    # ---- ASR thread ------------------------------------------------------------------------
    def _asr_loop(self) -> None:
        frame = 512
        try:
            while not self._stop.is_set():
                worked = False
                for sid, st in self.streams.items():
                    if st.asr_done:
                        continue
                    while st.ring.end - st.asr_cursor >= frame and not self._stop.is_set():
                        x, actual = st.ring.read(st.asr_cursor, frame)
                        if actual != st.asr_cursor:
                            st.dropped_samples += actual - st.asr_cursor
                            st.asr_cursor = actual
                            continue
                        if x.shape[0] < frame:
                            break
                        self._asr_frame(sid, st, x, st.asr_cursor)
                        st.asr_cursor += frame
                        worked = True
                    if st.source.finished and st.ring.end - st.asr_cursor < frame:
                        self._end_utterance(sid, st, discard=False)
                        st.asr_done = True
                        self._put(("asr_done", sid))
                if all(st.asr_done for st in self.streams.values()):
                    break
                if not worked:
                    first = next(iter(self.streams.values()))
                    first.ring.wait_until(first.asr_cursor + frame, timeout=0.01)
        except Exception as e:  # never die silently
            log.exception("ASR thread crashed")
            self.errors.append(f"asr: {e!r}")
            self._stop.set()

    def _asr_frame(self, sid: str, st: StreamState, x: np.ndarray, pos: int) -> None:
        d = st.vad.process(x, pos)
        now = st.timeline.time_of(pos + x.shape[0])
        if d.started_at is not None:
            st.utt_n += 1
            st.utt_id = f"{sid}-u{st.utt_n}"
            st.session = self.asr.new_session(st.timeline.time_of(d.started_at))
            onset = st.timeline.time_of(d.started_at + st.vad.preroll)
            st.speech_onsets.append(onset)
            self._put(("activity", sid, st.utt_id, "start", onset, st.local))   # "speaking…" marker
            pre, actual = st.ring.read(d.started_at, pos + x.shape[0] - d.started_at)
            st.session.accept(pre)
        elif st.session is not None and (d.is_speech or d.ended_at is not None):
            st.session.accept(x)
        if st.session is not None:
            upd = st.session.decode()
            if upd is not None:
                self._put(("asr", sid, st.utt_id, upd, now, st.local))
            if d.ended_at is not None:
                self._end_utterance(sid, st, discard=d.too_short)
            elif st.session.duration_s > self.s.asr.max_utterance_s:
                self._end_utterance(sid, st, discard=False)      # keep memory bounded
                st.utt_n += 1
                st.utt_id = f"{sid}-u{st.utt_n}"
                st.session = self.asr.new_session(now)
                self._put(("activity", sid, st.utt_id, "start", now, st.local))   # still speaking

    def _end_utterance(self, sid: str, st: StreamState, discard: bool) -> None:
        if st.session is None:
            return
        upd = st.session.finish()
        if discard and len(upd.words) <= 1:
            upd = AsrUpdate(words=[], n_stable=0, final=True)
        now = st.timeline.time_of(st.asr_cursor)
        self._put(("asr", sid, st.utt_id, upd, now, st.local))
        self._put(("activity", sid, st.utt_id, "end", now, st.local))
        st.session, st.utt_id = None, None

    # ---- diarizer thread -------------------------------------------------------------------
    def _diar_loop(self) -> None:
        step = SR // 10   # read in 100 ms pieces
        try:
            while not self._stop.is_set():
                worked = False
                for sid, st in self.streams.items():
                    if st.diar_done:
                        continue
                    avail = st.ring.end - st.diar_cursor
                    if avail >= step:
                        x, actual = st.ring.read(st.diar_cursor, avail)
                        if actual != st.diar_cursor:          # we fell behind the ring: restart
                            st.dropped_samples += actual - st.diar_cursor
                            st.diar.reset()
                            st.diar_base = actual
                        st.diar_cursor = actual + x.shape[0]
                        for fr in st.diar.feed(x):
                            self._emit_diar(sid, st, fr)
                        worked = True
                    elif st.source.finished and st.asr_done:
                        if avail > 0:
                            x, _ = st.ring.read(st.diar_cursor, avail)
                            st.diar_cursor += x.shape[0]
                            for fr in st.diar.feed(x):
                                self._emit_diar(sid, st, fr)
                        for fr in st.diar.flush():
                            self._emit_diar(sid, st, fr)
                        st.diar_done = True
                        self._put(("diar_done", sid))
                if all(st.diar_done for st in self.streams.values()):
                    break
                if not worked:
                    self._stop.wait(0.02)
        except Exception as e:
            log.exception("diarizer thread crashed")
            self.errors.append(f"diar: {e!r}")
            self._stop.set()

    def _emit_diar(self, sid: str, st: StreamState, fr: DiarFrames) -> None:
        abs_sample = st.diar_base + fr.start_sample
        t0 = st.timeline.time_of(abs_sample)
        self._put(("diar", sid, DiarFrames(t0=t0, frame_s=fr.frame_s, probs=fr.probs,
                                           start_sample=abs_sample)))

    # ---- main loop -------------------------------------------------------------------------
    def _to_sinks(self, ev) -> None:
        for s in self.sinks:
            try:
                s.emit(ev)
            except Exception:
                log.exception("sink %s failed", type(s).__name__)

    def status(self, st: StreamState) -> Status:
        lag = 0.0
        if st.source.realtime and st.blocks_in:
            lag = max(0.0, (self.clock.seconds() - st.timeline.time_of(st.asr_cursor)) * 1000)
        detail: dict = {"reanchors": st.timeline.reanchors, "gaps": st.timeline.gaps,
                        "drift_ms": round(st.timeline.last_error_s * 1000, 1),
                        "audio_t0": round(st.timeline.time_of(0), 4), "stream": st.source.stream_id,
                        "audio_s": round(st.asr_cursor / SR, 2)}
        fs = self.fusion.streams.get(st.source.stream_id)
        if fs is not None:
            detail.update(words=fs.n_words_committed, guessed=fs.n_guessed,
                          flicker=fs.n_flicker_suppressed, relabels=fs.n_relabels)
        if st.diar is not None and st.diar.step_ms:
            detail["diar_ms"] = round(float(np.median(st.diar.step_ms[-50:])), 1)
        state = st.state if st.state in ("starting", "attached", "detached", "paused", "stopped") else "attached"
        return Status(feed=st.source.label, state=state, lag_ms=round(lag, 1),
                      vram_mb=self.monitor.vram_mb, rss_mb=round(self.monitor.rss_mb, 1),
                      dropped_blocks=st.dropped_samples // 320, detail=detail)

    def run(self, max_seconds: float | None = None) -> None:
        self.monitor.start()
        threads = [threading.Thread(target=self._asr_loop, name="asr", daemon=True)]
        if any(st.diar is not None for st in self.streams.values()):
            threads.append(threading.Thread(target=self._diar_loop, name="diar", daemon=True))
        for st in self.streams.values():
            st.source.start(lambda b, st=st: self._on_block(st, b),
                            lambda s, d, st=st: self._on_state(st, s, d))
        for t in threads:
            t.start()
        t_start = time.monotonic()
        last_status = 0.0
        try:
            while True:
                try:
                    item = self._events.get(timeout=0.05)
                except queue.Empty:
                    item = None
                if item is not None:
                    self._handle(item)
                    while True:            # drain whatever else is waiting
                        try:
                            self._handle(self._events.get_nowait())
                        except queue.Empty:
                            break
                for sid, st in self.streams.items():
                    self.fusion.tick(sid, st.timeline.time_of(st.asr_cursor))
                if time.monotonic() - last_status >= 1.0:
                    last_status = time.monotonic()
                    for st in self.streams.values():
                        self._to_sinks(self.status(st))
                done = all(st.asr_done and st.diar_done for st in self.streams.values())
                if done and self._events.empty():
                    break
                if self._stop.is_set() and self._events.empty():
                    break
                if max_seconds is not None and time.monotonic() - t_start > max_seconds:
                    break
        except KeyboardInterrupt:
            log.info("interrupted")
        finally:
            self.shutdown(threads)

    def _handle(self, item) -> None:
        kind = item[0]
        if kind == "asr":
            _, sid, utt_id, upd, now, local = item
            self.fusion.on_asr(sid, utt_id, upd, now, local=local)
        elif kind == "activity":
            _, sid, utt_id, state, t_speech, local = item
            self.fusion.on_activity(sid, utt_id, state, t_speech, local=local)
        elif kind == "diar":
            _, sid, frames = item
            self.fusion.on_diar(sid, frames)
        elif kind == "state":
            st = self.streams[item[1]]
            self._to_sinks(self.status(st))

    def shutdown(self, threads: list[threading.Thread]) -> None:
        for st in self.streams.values():
            st.source.stop()
        self._stop.set()
        for t in threads:
            t.join(timeout=5)
        while True:
            try:
                self._handle(self._events.get_nowait())
            except queue.Empty:
                break
        self.fusion.flush(max((st.timeline.time_of(st.asr_cursor) for st in self.streams.values()),
                              default=0.0))
        for st in self.streams.values():
            st.state = "stopped"
            self._to_sinks(self.status(st))
        self.monitor.stop()
        for st in self.streams.values():
            if hasattr(st.diar, "close"):
                try:
                    st.diar.close()
                except Exception:
                    log.exception("closing diarizer")
        for s in self.sinks:
            try:
                s.close()
            except Exception:
                log.exception("sink close failed")
