"""The captioning engine: sources -> ring buffers -> (VAD+ASR thread, diarizer thread) -> fusion -> sinks.

Threads
* one reader thread per source (inside SubprocessPCMSource): stamps blocks, writes the ring buffer;
* ASR thread: for every stream, runs the voice gate and feeds speech to the streaming recognizer;
* diarizer thread: for every remote stream, feeds the audio to the streaming diarizer (all of it,
  or - CPU diarizer, [diar] vad_gate - everything but long pauses, see lcf/diar/gating.py);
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
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from lcf import cpu_topology, cuda_libs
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
    # G2b gating: the diarizer's own sample index differs from the ring's once pauses are skipped
    diar_fed: int = 0                  # samples fed to the diarizer
    diar_segments: list = field(default_factory=lambda: [(0, 0)])   # (diarizer sample, ring sample)
    diar_emitted: int = 0              # diarizer sample up to which frames were emitted
    diar_front: int = 0                # ring sample up to which speaker evidence exists (frames/skips)
    dgate: object | None = None        # lcf.diar.gating.DiarGate when pauses are skipped
    pending_cover: deque = field(default_factory=deque)   # (diarizer sample of a cut, skip end time)
    diar_skips: list = field(default_factory=list)       # (t0, t1) session times skipped (bounded)
    diar_jumps: list = field(default_factory=list)       # (t0, t1) skipped ahead: diarizer fell behind
    diar_dropped: int = 0              # samples the diarizer lost to the ring buffer (must stay 0)
    last_jump: float | None = None     # session time of the last skip-ahead (degraded_diarization)
    recovered: bool = False            # ...and whether the diarizer has kept up again since
    low_since: float | None = None     # backlog below 2.5 s continuously since (session s)
    recoveries: list = field(default_factory=list)       # session times degraded_diarization ended
    spk_base: int = 0                  # speaker index of the diarizer's speaker 0 (moves on at each reset)
    diar_resets: int = 0               # diarizer restarts (skip-ahead, recovery, ring overrun)
    reset_pending: bool = False        # recovery: restart the diarizer on its own thread
    pace_q: deque = field(default_factory=deque)         # (now, staleness, lag) from the diarizer
    pacing: dict | None = None         # real-time feeds: lag / backlog series, adaptive wait, watchdog
    session: object | None = None      # current ASR utterance session
    utt_id: str | None = None
    utt_n: int = 0
    state: str = "starting"
    state_detail: str = ""
    blocks_in: int = 0
    dropped_samples: int = 0
    asr_done: bool = False
    diar_done: bool = False
    detaching: bool = False            # detach requested: finish this stream, then remove it
    paused: bool = False               # audio is dropped while paused (models keep running)
    echo: object | None = None         # EchoGuard for a microphone stream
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


UNKNOWN_SPEAKER = "SPEAKER_??"


def _unlabelled(c, pending: bool = False):
    """A copy of a caption line shown without a speaker (voice check: undecided, or failed)."""
    words = [w.model_copy(update={"speaker": UNKNOWN_SPEAKER, "unsure": None if pending else True})
             for w in c.words]
    return c.model_copy(update={"speaker": UNKNOWN_SPEAKER, "words": words, "pending": True if pending else None})


def rss_mb(pid: int | None = None) -> float:
    from lcf import platform
    return platform.rss_mb(pid)


# Measured GPU memory per model (docs/results.md, reports/profile.json), with a little headroom.
ASR_GPU_MB = 2500               # speech model through sherpa-onnx (2,278 MB measured)
ASR_GPU_MB_ORT = 1700           # ... through lcf's ONNX Runtime runner (1,454-1,486 MB measured)
DIAR_GPU_MB = 700               # diarizer (632 MB alone; +560 MB next to the ORT speech model)

# Device profiles ([runtime] profile). "auto" picks the first that fits in the free GPU memory.
PROFILES = {
    "gpu":      {"asr": "cuda", "diar": "cuda"},   # fastest speaker labels; ~2.0 GB GPU memory
    "gpu-lite": {"asr": "cuda", "diar": "cpu"},    # ~1.5 GB GPU memory; speaker labels ~0.7 s later
    "cpu":      {"asr": "cpu", "diar": "cpu"},     # no GPU; needs a fast multi-core CPU
}
# The diarizer on the CPU takes ~0.4 s per 0.48 s step on a 4-performance-core laptop CPU: with the
# GPU profile's 1.5 s wait, 62 % of words were committed with a guessed speaker (accuracy 94.4 %).
# Waiting up to 2.5 s keeps the accuracy (99.7 %, 2 % guessed; 5-min AMI run, 2026-12-05).
CPU_DIAR_THREADS = 4
CPU_DIAR_MAX_WAIT_MS = 2500


def asr_gpu_mb(settings: Settings) -> int:
    from lcf.asr.sherpa_transducer import engine_for
    try:
        return ASR_GPU_MB_ORT if engine_for(settings, "cuda") == "ort" else ASR_GPU_MB
    except Exception:
        return ASR_GPU_MB


def _diar_on_cpu(s: Settings) -> None:
    s.diar.provider = "cpu"
    s.diar.num_threads = max(s.diar.num_threads, CPU_DIAR_THREADS)
    s.fusion.max_wait_ms = max(s.fusion.max_wait_ms, CPU_DIAR_MAX_WAIT_MS)


def apply_profile(settings: Settings, notices: list[str]) -> Settings:
    """Place each model on a device ([runtime] profile), then make sure it fits the free GPU memory."""
    prof = getattr(settings.runtime, "profile", "auto") or "auto"
    if prof != "auto":
        if prof not in PROFILES:
            raise ValueError(f"unknown profile {prof!r}; use auto, {', '.join(PROFILES)}")
        s = settings.model_copy(deep=True)
        s.asr.provider = PROFILES[prof]["asr"]
        if s.asr.provider == "cpu":
            s.asr.num_threads = max(s.asr.num_threads, 4)
        if PROFILES[prof]["diar"] == "cpu":
            _diar_on_cpu(s)
        else:
            s.diar.provider = "cuda"
        settings = s
    elif settings.diar.provider == "cpu" and settings.asr.provider == "cuda":
        settings = settings.model_copy(deep=True)
        _diar_on_cpu(settings)
    out = fit_to_gpu(settings, notices)
    log.info("profile %s: speech model on %s, diarizer on %s%s", prof, out.asr.provider,
             out.diar.provider if out.diar.enabled else "-",
             f" (fusion waits up to {out.fusion.max_wait_ms} ms)" if out.diar.provider == "cpu" else "")
    return out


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
    asr_mb = asr_gpu_mb(settings)
    need = asr_mb * want_asr + DIAR_GPU_MB * want_diar
    if free >= need:
        return settings
    s = settings.model_copy(deep=True)
    moved = []
    if want_asr and free < asr_mb:
        s.asr.provider = "cpu"
        s.asr.num_threads = max(s.asr.num_threads, 4)
        moved.append("speech model")
        free_left = free
    else:
        free_left = free - asr_mb * want_asr
    if want_diar and free_left < DIAR_GPU_MB:
        _diar_on_cpu(s)
        moved.append("diarizer")
    who = f" Using the GPU: {', '.join(users)}." if users else ""
    lag = " Captions may lag behind on the CPU." if "speech model" in moved else ""
    notices.append(f"only {free:.0f} MB GPU memory free (need ~{need} MB): running the {' and '.join(moved)} "
                   f"on the CPU.{who}{lag} Free the GPU and restart for full speed.")
    log.warning(notices[-1])
    return s


def _switch(value: str, auto: bool) -> bool:
    """A G2b switch: "auto" -> `auto`; on/true/1 -> True; anything else -> False."""
    v = str(value).lower()
    return auto if v == "auto" else v in ("on", "true", "1")


def real_time_1x(src) -> bool:
    """Live feeds and 1x replays: session time and audio time advance together, so lag numbers
    mean something (max-speed and slowed replays: no adaptive wait, no watchdog)."""
    return bool(getattr(src, "realtime", False)) and getattr(src, "pace", 0) in (0, 1, 0.0, 1.0)


def new_pacing(fcfg, adaptive: bool, watchdog: bool | None = None) -> dict:
    from lcf.fusion.pacing import AdaptiveWait, BacklogWatchdog
    watchdog = adaptive if watchdog is None else watchdog
    return {"adapt": AdaptiveWait(fcfg.wait_after_word_ms, start_ms=fcfg.max_wait_ms) if adaptive else None,
            "dog": BacklogWatchdog() if watchdog else None,
            "stale": deque(maxlen=20000), "lag": deque(maxlen=20000), "backlog": deque(maxlen=20000),
            "max_wait": [], "warnings": []}


def _short(e: Exception) -> str:
    msg = str(e).strip().splitlines()
    tail = [m for m in msg if m.strip()]
    text = tail[-1] if tail else type(e).__name__
    return "out of GPU memory" if "allocate" in text.lower() or "memory" in text.lower() else text[:120]


class Engine:
    """Captioning engine. Feeds can be attached / detached / paused while it runs (hot-switching):
    the models are created once; a new feed gets a fresh ring buffer and clock mapping and reuses
    an idle diarizer (its state reset). With persistent=True, run() keeps going with no feeds
    (daemon mode) until stop(); otherwise it ends when every feed has finished (files, tests)."""

    def __init__(self, settings: Settings, sources: list[AudioVideoSource],
                 sinks: list[CaptionEventSink], asr=None, diar_factory: Callable | None = None,
                 vad_factory: Callable | None = None, persistent: bool = False) -> None:
        self.s = settings
        self.persistent = persistent
        self._lock = threading.RLock()        # guards self.streams and the diarizer pool
        self._diar_free = threading.Condition(self._lock)
        self._running = False
        self._diar_pool: list = []
        self._sid_counts: dict[str, int] = {}
        self.clock = SessionClock()
        self.sinks = sinks
        self._stop = threading.Event()
        self._events: queue.Queue = queue.Queue(maxsize=2000)
        self.monitor = ResourceMonitor()
        self.errors: list[str] = []

        self.notices: list[str] = []         # device fallbacks etc., shown to the user by the CLI
        cuda_libs.preload(settings.runtime.cuda_lib_dirs)
        if asr is None:
            settings = self.s = apply_profile(settings, self.notices)
            asr = self._build_asr(settings)
        self.asr = asr
        # caption languages: loaded models stay in memory (switching back is instant); new ones load
        # in the background while the current language keeps captioning
        self._lang_lock = threading.Lock()
        self._asr_cache: OrderedDict[str, tuple] = OrderedDict({settings.runtime.language: (asr, settings)})
        self._lang_target = settings.runtime.language
        self._lang_loading: set[str] = set()
        self.on_language: Callable[[str, str, str | None], None] | None = None  # (code, status, error)
        if vad_factory is None:
            from lcf.vad.silero import SileroVAD
            vpath = str(settings.runtime.models_path / settings.models["vad"]["silero"]["file"])
            v = settings.vad
            vad_factory = lambda: SileroVAD(vpath, v.threshold_on, v.threshold_off, v.preroll_ms,  # noqa: E731
                                            v.hangover_ms, v.min_speech_ms)
        if diar_factory is None and settings.diar.enabled:
            mode = settings.diar.process
            # a worker process only when sherpa-onnx owns CUDA here (two ONNX Runtime CUDA builds crash
            # one process); with lcf's own speech runner both models share one runtime and CUDA context
            if mode == "separate" or (mode == "auto" and settings.diar.provider == "cuda"
                                      and cuda_libs.cuda_owner() == "sherpa"):
                diar_factory = lambda: self._build_gpu_diar(settings)  # noqa: E731
            else:
                from lcf.diar.sortformer import build_from_settings as build_diar
                diar_factory = lambda: build_diar(settings, ac=self._power)  # noqa: E731

        # G2b (diarizer on the CPU): pause gating, core pinning, adaptive wait - each its own switch
        self.on_notice: Callable[[str], None] | None = None    # short messages for the user (daemon)
        diar_cpu = settings.diar.enabled and settings.diar.provider == "cpu"
        self.gate_on = settings.diar.enabled and _switch(settings.diar.vad_gate, diar_cpu)
        self.adaptive_on = _switch(settings.fusion.adaptive_wait, diar_cpu)
        # safeguard (G2b round 2): any device, live feeds only - warn, and skip ahead when far behind
        self.safeguard_on = settings.diar.enabled and _switch(getattr(settings.diar, "safeguard", "on"), True)
        self.max_backlog = int(float(getattr(settings.diar, "max_backlog_s", 10.0)) * SR)
        self.live_read = max(SR // 10, int(settings.diar.chunk_len) * 1280)   # 0.48 s: one step
        self._cpus_at_start = sorted(cpu_topology.get_affinity() or [])   # to undo pinning later
        self._pin_gen = 0                     # bumped when the diarizer thread must re-pin itself
        # pinning + spinning follow the power source (G2b round 2): full speed only when plugged in
        from lcf import power
        self._power = power.on_ac()
        self._diar_cpu_inproc = diar_cpu and settings.diar.process != "separate"
        self.power_auto = self._diar_cpu_inproc and "auto" in (str(settings.diar.pin_cores),
                                                               str(settings.diar.allow_spinning))
        self.power_events: list[tuple[float, bool | None]] = []   # (session time, on mains) changes
        self._power_checked = 0.0
        self.pins = cpu_topology.plan(self._diar_cpu_inproc, settings.diar.pin_cores,
                                      settings.engine.pin_other_threads, ac=self._power)
        if self.pins["diar"] or self.pins["other"]:
            log.info("thread pinning: diarizer %s, speech/speaker threads %s (%s)",
                     self.pins["diar"] or "-", self.pins["other"] or "-", self.pins["why"])
        if self.pins["diar"] and diar_factory is not None:
            # ONNX Runtime's workers copy the mask of the thread creating the session
            base_factory, cpus = diar_factory, self.pins["diar"]

            def diar_factory(base_factory=base_factory, cpus=cpus):
                with cpu_topology.thread_affinity(cpus):
                    return base_factory()
        self._vad_factory, self._diar_factory = vad_factory, diar_factory
        self.streams: dict[str, StreamState] = {}
        new = [self._make_stream(src) for src in sources]
        max_spk = max([getattr(st.diar, "max_speakers", 4) for st in new if st.diar is not None]
                      or [settings.diar.max_speakers])
        self.speakers = None
        self._fusion_cfg = settings.fusion
        self._gate_shown: dict = {}                     # voice check: lines shown with a speaker
        self._gate_relabelled: set = set()              # ...and lines relabelled before their check
        self.fusion = Fusion(settings.fusion, max_spk, self._to_sinks, self.clock.seconds)
        for st in new:                         # register streams up front with their timing mode
            self._register(st)
        self.speakers = self._build_speakers(settings, max_spk)
        if settings.fusion.voice_check == "on" and self.speakers is None:
            self.notices.append("voice check is on but the voice model is not available: "
                                "speaker labels use the confidence cut-off only")
        self.vocabulary: list[str] = []                 # custom words (hotwords) for new utterances
        if settings.vocabulary.enabled:
            from lcf.asr import vocabulary as V
            self.vocabulary = V.load(settings.vocabulary.file or None)
        if persistent and diar_factory is not None and not self._diar_pool and \
                not any(st.diar for st in new):
            self._release_diar(self._take_diar())   # load the diarizer now, not at first attach
        if settings.runtime.preload_languages:
            self.preload_languages(settings.runtime.preload_languages)

    def _build_speakers(self, settings: Settings, max_spk: int):
        """Speaker naming / recognition (Milestone 4); None when off or the voice model is missing."""
        if not settings.speakers.enabled or not settings.diar.enabled:
            return None
        try:
            from lcf.speakers.embedder import build_from_settings as build_emb
            from lcf.speakers.identify import SpeakerIdentifier
            from lcf.speakers.store import ProfileStore
            emb = build_emb(settings)
            if emb is None:
                return None
            store = ProfileStore(settings.server.sessions_db, settings.speakers.max_profile_weight)
        except Exception as e:                       # naming is optional: captions must still run
            log.warning("speaker naming unavailable: %s", e)
            return None
        return SpeakerIdentifier(settings.speakers, emb, store, self.audio_for,
                                 lambda ev: self._put(("names", ev)), max_spk, cpus=self.pins["other"],
                                 labels=self.fusion.labels, vcfg=settings.fusion,
                                 on_verdict=lambda ev, ok, info: self._put(("verdict", ev, ok, info)))

    def audio_for(self, stream_id: str, t0: float, t1: float):
        """Audio of a stream between two session times, if still in its ring buffer."""
        st = self.streams.get(stream_id)
        if st is None or t1 <= t0:
            return None
        s0 = st.timeline.sample_of(t0)
        n = int((t1 - t0) * SR)
        x, actual = st.ring.read(s0, n)
        if actual != s0 or x.shape[0] < n * 0.9:
            return None                              # already overwritten / not there yet
        return x

    def set_language(self, code: str, wait: bool = False) -> str:
        """Switch the caption language while running. Returns "ready" when the switch happened
        (the model was already loaded) or "loading": the model loads in the background while the
        current language keeps captioning, then is used from the next sentence on (sentences in
        progress finish with the old one); `on_language(code, "ready" | "failed", error)` reports
        the end. With wait=True, loads first and returns "ready" (or raises)."""
        from lcf.asr import languages as L
        if code not in self.s.models.get("asr", {}):
            raise ValueError(f"unknown language {code!r}")
        if not L.installed(self.s, code):
            raise ValueError(f"language {code!r} is not installed")
        with self._lang_lock:
            self._lang_target = code
            hit = self._asr_cache.get(code)
            if hit is not None:
                self._asr_cache.move_to_end(code)
                self._use_language(code, *hit)
                return "ready"
            if code in self._lang_loading and not wait:
                return "loading"
            self._lang_loading.add(code)
        if wait:
            self._load_language(code, notify=False, raise_errors=True)
            return "ready"
        threading.Thread(target=self._load_language, args=(code,), name=f"load-{code}", daemon=True).start()
        return "loading"

    def preload_languages(self, codes: list[str]) -> list[str]:
        """Load these languages in the background without switching, so switching is instant."""
        from lcf.asr import languages as L
        started = []
        for code in codes:
            if code not in self.s.models.get("asr", {}) or not L.installed(self.s, code):
                log.warning("cannot preload language %r (unknown or not installed)", code)
                continue
            with self._lang_lock:
                if code in self._asr_cache or code in self._lang_loading:
                    continue
                self._lang_loading.add(code)
            threading.Thread(target=self._load_language, args=(code,), name=f"load-{code}",
                             daemon=True).start()
            started.append(code)
        return started

    @property
    def languages_loaded(self) -> list[str]:
        with self._lang_lock:
            return list(self._asr_cache)

    def _load_language(self, code: str, notify: bool = True, raise_errors: bool = False) -> None:
        t0 = time.monotonic()
        try:
            s2 = self.s.model_copy(deep=True)
            s2.runtime.language = code
            asr = self._build_asr(s2)              # may fall back to the CPU, like at start-up
        except Exception as e:
            with self._lang_lock:
                self._lang_loading.discard(code)
            log.exception("loading caption language %s failed", code)
            if notify and self.on_language:
                self.on_language(code, "failed", _short(e))
            if raise_errors:
                raise
            return
        with self._lang_lock:
            self._lang_loading.discard(code)
            self._asr_cache[code] = (asr, s2)
            switch = self._lang_target == code
            if switch:
                self._asr_cache.move_to_end(code)
                self._use_language(code, asr, s2)
            self._evict_languages()
        log.info("language %s loaded in %.1f s%s", code, time.monotonic() - t0, "" if switch else " (preloaded)")
        if switch and notify and self.on_language:
            self.on_language(code, "ready", None)

    def _use_language(self, code: str, asr, settings: Settings) -> None:
        self.asr, self.s = asr, settings            # atomic swap; sessions in progress keep the old one
        log.info("caption language: %s (%s)", code, getattr(asr, "name", ""))

    def _evict_languages(self) -> None:
        """Keep at most `max_language_models` models (only the one in use when keep_language_models
        is off), plus preloaded ones; the one in use always stays."""
        rt = self.s.runtime
        keep = (max(1, rt.max_language_models) if rt.keep_language_models else 1) + len(rt.preload_languages)
        for code in list(self._asr_cache):
            if len(self._asr_cache) <= keep:
                break
            if code != self.s.runtime.language and code not in rt.preload_languages:
                del self._asr_cache[code]            # freed once no session uses it
                log.info("unloaded caption language %s", code)

    def set_vocabulary(self, terms: list[str], save: bool = True) -> list[str]:
        """Replace the custom words; the next utterance on every feed uses them."""
        from lcf.asr import vocabulary as V
        terms = V.save(terms, self.s.vocabulary.file or None) if save else V.clean(terms)
        self.vocabulary = terms
        return terms

    @property
    def vocabulary_active(self) -> bool:
        return bool(getattr(self.asr, "supports_hotwords", False))

    def name_speaker(self, stream_id: str, label: str, name: str) -> dict:
        if self.speakers is None:
            raise ValueError("speaker naming is off (voice model missing or [speakers] enabled = false)")
        return self.speakers.name(stream_id, label, name)

    # ---- feeds: attach / detach / pause (any thread) ----------------------------------------
    def _take_diar(self, handover_wait_s: float = 3.0):
        with self._diar_free:
            # a feed being detached hands its diarizer over within a step or two: wait for it
            # rather than loading a second one (on the GPU that is another ~0.6 GB worker)
            deadline = time.monotonic() + handover_wait_s
            while not self._diar_pool and any(st.detaching and st.diar is not None and not st.diar_done
                                              for st in self.streams.values()):
                left = deadline - time.monotonic()
                if left <= 0:
                    break
                self._diar_free.wait(left)
            if self._diar_pool:
                return self._diar_pool.pop()
        d = self._diar_factory()
        if getattr(d, "pid", None):            # count diarizer worker processes in VRAM / RAM
            self.monitor.pids.add(d.pid)
        return d

    def _release_diar(self, d) -> None:
        d.reset()
        with self._diar_free:
            self._diar_pool.append(d)
            self._diar_free.notify_all()

    def _make_stream(self, src: AudioVideoSource) -> StreamState:
        local = src.channel == "local"
        st = StreamState(
            # max-speed replays run far ahead of real time: keep 5 min so audio of a line is still
            # there when it is committed (speaker voices are taken from it); live feeds need 30 s
            source=src, ring=RingBuffer(int((self.s.audio.ring_seconds if src.realtime
                                             else max(self.s.audio.ring_seconds, 300.0)) * SR)),
            timeline=StreamTimeline(self.clock, SR, self.s.audio.max_drift_ms / 1000,
                                    self.s.audio.drift_window_s, realtime=src.realtime),
            vad=self._vad_factory(), local=local,
            diar=self._take_diar() if (self._diar_factory and not local) else None,
        )
        st.diar_done = st.diar is None
        if st.diar is not None and self.gate_on:
            from lcf.diar.gating import DiarGate, tail_samples
            d, v = self.s.diar, self.s.vad
            st.dgate = DiarGate(d.gate_threshold_on, d.gate_threshold_off, hangover=SR * v.hangover_ms // 1000,
                                preroll=SR * d.gate_preroll_ms // 1000,
                                tail=tail_samples(d.chunk_len, d.right_context, self.s.fusion.wait_after_word_ms),
                                min_skip=int(d.gate_min_skip_s * SR))
        if st.diar is not None and real_time_1x(src):
            st.pacing = new_pacing(self.s.fusion, self.adaptive_on, self.adaptive_on or self.safeguard_on)
        if local and self.s.echo.enabled:
            from lcf.echo import EchoGuard
            e = self.s.echo
            st.echo = EchoGuard(threshold=e.threshold, max_lag_s=e.max_lag_ms / 1000,
                                double_talk_ratio=e.double_talk_ratio)
        return st

    def _register(self, st: StreamState) -> str:
        with self._lock:
            base = st.source.stream_id        # ids are never reused within a session
            n = self._sid_counts.get(base, 0)
            sid = base if n == 0 else f"{base}-{n + 1}"
            while sid in self.streams:
                n += 1
                sid = f"{base}-{n + 1}"
            self._sid_counts[base] = n + 1
            st.source.stream_id = sid
            self.streams[sid] = st
            fs = self.fusion.stream(sid, local=st.local, allow_guess=st.source.realtime)
            # the no-guess hold applies from the first word, not only after the first backlog sample
            fs.paced = fs.paced or st.pacing is not None
            if self._running:
                self._start_source(st)
        return sid

    def _start_source(self, st: StreamState) -> None:
        st.source.start(lambda b, st=st: self._on_block(st, b),
                        lambda s, d, st=st: self._on_state(st, s, d))

    def attach(self, source: AudioVideoSource) -> str:
        """Add a feed while running; returns its stream id (made unique if needed)."""
        sid = self._register(self._make_stream(source))
        log.info("attached %s (%s)", sid, source.label)
        self._put(("state", sid))
        return sid

    def detach(self, stream_id: str) -> bool:
        """Stop a feed: its open sentence is committed, then the stream is removed."""
        with self._lock:
            st = self.streams.get(stream_id)
            if st is None or st.detaching:
                return False
            st.detaching = True
        # stopping a capture process can take a moment (ffmpeg flushing); its audio is already
        # ignored, so don't make the switch wait for it
        threading.Thread(target=st.source.stop, name=f"stop-{stream_id}", daemon=True).start()
        log.info("detaching %s", stream_id)
        return True

    def set_paused(self, paused: bool, stream_id: str | None = None) -> list[str]:
        """Pause/resume one feed or all; while paused its audio is dropped."""
        with self._lock:
            sts = [(sid, st) for sid, st in self.streams.items() if stream_id in (None, sid)]
        for sid, st in sts:
            st.paused = paused
            self._put(("state", sid))
        return [sid for sid, _ in sts]

    def feeds(self) -> list[dict]:
        with self._lock:
            out = []
            for sid, st in self.streams.items():
                node = getattr(st.source, "node", None)       # PipeWire app feeds know their process
                out.append({"stream_id": sid, "label": st.source.label, "local": st.local,
                            "state": "paused" if st.paused else st.state, "detaching": st.detaching,
                            "pid": getattr(node, "pid", None),
                            "serial": getattr(node, "serial", None),
                            "app": (getattr(node, "binary", "") or getattr(node, "app_name", "")) if node else
                                   getattr(st.source, "app", ""),
                            "mic": getattr(st.source, "target", None) if st.local else None})
            return out

    def stop(self) -> None:
        self._stop.set()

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
        if st.paused or st.detaching:
            return
        if not st.source.realtime:
            # max-speed replay: wait for the slowest reader instead of overwriting unread audio
            limit = st.ring.capacity - b.samples.shape[0] - SR
            if self.voice_gate:
                # a line ends only after the diarizer has covered it; keep 60 s behind the diarizer
                # so its audio is still there to voice-check (live, the 30 s ring is far ahead)
                limit -= 60 * SR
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
        cpu_topology.set_affinity(self.pins["other"])      # experimental switch; no-op when off
        try:
            while not self._stop.is_set():
                worked = False
                with self._lock:
                    items = list(self.streams.items())
                for sid, st in items:
                    if st.asr_done:
                        continue
                    if st.paused and st.session is not None:
                        self._end_utterance(sid, st, discard=False)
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
                    if (st.source.finished or st.detaching) and st.ring.end - st.asr_cursor < frame:
                        self._end_utterance(sid, st, discard=False)
                        if st.dgate is not None:
                            st.dgate.finish(st.ring.end)
                        st.asr_done = True
                        self._put(("asr_done", sid))
                if not self.persistent and items and all(st.asr_done for _, st in items):
                    break
                if not worked:
                    live = [st for _, st in items if not st.asr_done]
                    if live:
                        live[0].ring.wait_until(live[0].asr_cursor + frame, timeout=0.01)
                    else:
                        self._stop.wait(0.02)
        except Exception as e:  # never die silently
            log.exception("ASR thread crashed")
            self.errors.append(f"asr: {e!r}")
            self._stop.set()

    def _is_echo(self, st: StreamState, pos_end: int) -> bool:
        """Microphone frame ending at pos_end: is it only the call's audio coming back?"""
        remote = next((r for r in self.streams.values() if not r.local and not r.detaching), None)
        if remote is None:
            return False
        win = SR                                      # compare the last second
        mic, actual = st.ring.read(pos_end - win, win)
        if actual != pos_end - win or mic.shape[0] < win:
            return False
        t1 = st.timeline.time_of(pos_end)
        lag = st.echo.max_lag_s
        r = self.audio_for(remote.source.stream_id, t1 - 1.0 - lag, t1)
        return st.echo.check(mic, r)

    def _asr_frame(self, sid: str, st: StreamState, x: np.ndarray, pos: int) -> None:
        if st.echo is not None and self._is_echo(st, pos + x.shape[0]):
            x = np.zeros_like(x)                     # echo of the call: the voice gate hears silence
        d = st.vad.process(x, pos)
        if st.dgate is not None:                     # the diarizer's own, more sensitive gate
            st.dgate.observe(d.prob, pos, pos + x.shape[0])
        now = st.timeline.time_of(pos + x.shape[0])
        if d.started_at is not None:
            st.utt_n += 1
            st.utt_id = f"{sid}-u{st.utt_n}"
            st.session = self.asr.new_session(st.timeline.time_of(d.started_at), self.vocabulary or None)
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
                st.session = self.asr.new_session(now, self.vocabulary or None)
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
        cpu_topology.set_affinity(self.pins["diar"])       # performance cores (G2b); no-op when off
        gen = self._pin_gen
        try:
            while not self._stop.is_set():
                if gen != self._pin_gen:                    # pinning changed (power source, GPU)
                    gen = self._pin_gen
                    cpu_topology.set_affinity(self.pins["diar"] or self._cpus_at_start)
                worked = False
                with self._lock:
                    items = list(self.streams.items())
                for sid, st in items:
                    if st.diar_done:
                        continue
                    if st.detaching:
                        # switching feeds: hand the diarizer over now instead of finishing the old
                        # feed's last second (those words keep the speakers seen so far / a guess)
                        self._release_diar(st.diar)
                        st.diar_done = True
                        self._put(("diar_done", sid))
                        continue
                    final = st.source.finished and st.asr_done
                    if self._diar_pump(sid, st, step, final):
                        worked = True
                    if final:
                        rest = st.ring.end - st.diar_cursor
                        if rest > 0:                          # whatever is left: feed it
                            x, actual = st.ring.read(st.diar_cursor, rest)
                            st.diar_cursor = actual + x.shape[0]
                            st.diar_fed += x.shape[0]
                            for fr in st.diar.feed(x):
                                self._emit_diar(sid, st, fr)
                        for fr in st.diar.flush():
                            self._emit_diar(sid, st, fr)
                        self._release_covers(sid, st, everything=True)
                        if self.persistent:                   # hand the diarizer to the next feed
                            self._release_diar(st.diar)
                        st.diar_done = True
                        self._put(("diar_done", sid))
                if not self.persistent and items and all(st.diar_done for _, st in items):
                    break
                if not worked:
                    self._stop.wait(0.02)
        except Exception as e:
            log.exception("diarizer thread crashed")
            self.errors.append(f"diar: {e!r}")
            self._stop.set()

    def _diar_pump(self, sid: str, st: StreamState, step: int, final: bool) -> bool:
        """Feed (or, with the pause gate, skip) the stream's new audio. True if anything happened."""
        worked = False
        live = self.safeguard_on and st.source.realtime and not final
        if st.reset_pending:                      # degraded_diarization just ended (amendment 6)
            st.reset_pending = False
            self._restart_diar(sid, st)
        while not self._stop.is_set():
            if live and self._skip_ahead(sid, st):
                worked = True
            cap = None
            if self.forced_cuts is not None:      # experiment: skip-aheads at fixed audio positions
                r = self._forced_cut(sid, st)
                if r == "skipped":
                    worked = True
                    continue
                if r == "wait":
                    break
                cap = r
            avail = st.ring.end - st.diar_cursor
            if st.dgate is None:
                act, want = "feed", avail
            else:
                act, want = st.dgate.next_action(st.diar_cursor, st.diar_fed)
            if act == "skip":
                self._diar_skip(sid, st, want)
                worked = True
                continue
            n = min(want, avail)
            if not live:                          # replays: frames reach fusion in pieces; one huge
                n = min(n, self.REPLAY_READ)      # read would outrun its 120 s speaker timeline
            capped = cap is not None and cap <= n
            if capped:
                n = cap
            if act == "wait" or n <= 0:
                break
            # read in pieces of >= 100 ms; with the gate, a short piece it asked for exactly is fine
            if n < step and not final and not capped and (st.dgate is None or n < want):
                break
            if live:                              # one diarizer step per read: the skip check runs often
                n = min(n, self.live_read)
            x, actual = st.ring.read(st.diar_cursor, n)
            if actual != st.diar_cursor:          # we fell behind the ring: restart there
                st.dropped_samples += actual - st.diar_cursor
                st.diar_dropped += actual - st.diar_cursor
                st.diar_cursor = actual
                self._restart_diar(sid, st, flush=False)
                continue
            st.diar_cursor += x.shape[0]
            st.diar_fed += x.shape[0]
            for fr in st.diar.feed(x):
                self._emit_diar(sid, st, fr)
            worked = True
            if st.dgate is None and not (live and st.ring.end - st.diar_cursor >= self.live_read) \
                    and not final:                # at the end: everything, in REPLAY_READ pieces
                break
        return worked

    REPLAY_READ = 10 * SR                   # largest diarizer read when not live
    SKIP_KEEP = 5 * SR                      # after a skip-ahead the diarizer goes on with the last 5 s (amendment 8)

    # ---- experiment hook (scripts/g2b_cut_replay.py): skip-aheads forced at fixed ring samples ----
    forced_cuts: dict | None = None         # {"cuts": [(a, b), ...], "recover_at": sample|None}
    RESET_ON_JUMP = False                   # amendment 8: no restart at a skip-ahead (amendment 6's opt2 failed)
    RESET_ON_RECOVERY = True                # restart with fresh labels when degraded_diarization ends

    def _forced_cut(self, sid: str, st: StreamState):
        """None/int: read on (at most int samples); "wait": the cut's end hasn't arrived; "skipped"."""
        fc = self.forced_cuts
        ra = fc.get("recover_at")
        if ra is not None and st.diar_cursor >= ra and not fc.get("recovered"):
            fc["recovered"] = True
            if self.RESET_ON_RECOVERY:
                self._restart_diar(sid, st)
            self._put(("diar_recovered", sid))   # fusion and the identifier, in order, on the main thread
            return "skipped"
        cuts = fc["cuts"]
        while cuts and cuts[0][1] <= st.diar_cursor:
            cuts.pop(0)
        if not cuts:
            return None if ra is None or fc.get("recovered") else max(ra - st.diar_cursor, 1)
        a, b = cuts[0]
        if st.diar_cursor < a:
            nxt = a if ra is None or fc.get("recovered") else min(a, ra)
            return max(nxt - st.diar_cursor, 1)
        if st.ring.end < b + 1280:
            return "wait"
        self._finish_frame(sid, st)
        n = b - st.diar_cursor
        cuts.pop(0)
        if n <= 0:
            return "skipped"
        self._jump(sid, st, n)
        return "skipped"

    def _finish_frame(self, sid: str, st: StreamState) -> bool:
        """Feed the rest of the diarizer's current 80 ms frame; False if that audio isn't there."""
        r = st.diar_fed % 1280
        if not r:
            return True
        need = 1280 - r
        if st.ring.end - st.diar_cursor < need:
            return False
        x, actual = st.ring.read(st.diar_cursor, need)
        if actual != st.diar_cursor:
            return False                         # the read loop handles (and counts) an overrun
        st.diar_cursor += x.shape[0]
        st.diar_fed += x.shape[0]
        for fr in st.diar.feed(x):
            self._emit_diar(sid, st, fr)
        return True

    def _restart_diar(self, sid: str, st: StreamState, flush: bool = True) -> None:
        """Amendment 6: emit what the diarizer has (flush), clear its state and go on with fresh
        speaker indices, so no label joins audio from before and after the restart."""
        if flush:
            for fr in st.diar.flush():
                self._emit_diar(sid, st, fr)
        st.diar.reset()
        st.diar_base = st.diar_cursor
        st.diar_fed = st.diar_emitted = 0
        st.diar_segments = [(0, st.diar_cursor)]
        self._release_covers(sid, st, everything=True)
        st.diar_front = max(st.diar_front, st.diar_cursor)
        st.spk_base += int(getattr(st.diar, "max_speakers", 0) or self.s.diar.max_speakers)
        st.diar_resets += 1

    def _jump(self, sid: str, st: StreamState, n: int) -> tuple[float, float]:
        """Skip n samples ahead (the diarizer is behind); restart it first if RESET_ON_JUMP (off since amendment 8)."""
        if self.RESET_ON_JUMP:
            self._restart_diar(sid, st)
        t0, t1 = self._diar_skip(sid, st, n, kind="behind")
        if self.speakers is not None:
            self.speakers.on_skip_ahead(sid, t0, t1)
        return t0, t1

    def _skip_ahead(self, sid: str, st: StreamState) -> bool:
        """Safeguard: the diarizer is more than max_backlog_s behind the newest audio. Jump to recent
        audio (a cut, like a skipped pause); words in the jumped span get an unknown speaker."""
        if st.ring.end - st.diar_front <= self.max_backlog:
            return False
        if not self._finish_frame(sid, st):      # finish the diarizer's current 80 ms frame first
            return False
        n = st.ring.end - min(self.SKIP_KEEP, self.max_backlog // 2) - st.diar_cursor
        if n <= 0:
            return False
        st.last_jump = self.clock.seconds()
        st.recovered, st.low_since = False, None
        log.warning("[%s] speaker labels %.1f s behind: diarizer skipped ahead %.1f s", sid,
                    (st.ring.end - st.diar_front + n) / SR, n / SR)
        self._jump(sid, st, n)
        self._put(("diar_behind", sid))
        return True

    def _diar_skip(self, sid: str, st: StreamState, n: int, kind: str = "pause") -> tuple[float, float]:
        """Skip n samples (a pause, or - safeguard - audio the diarizer is too far behind on): the
        diarizer doesn't see them; its next sample maps after them."""
        c = st.diar_cursor
        if kind == "pause":
            st.dgate.skipped(c, n)
        st.diar_cursor = c + n
        if st.diar_segments[-1][0] == st.diar_fed:
            st.diar_segments[-1] = (st.diar_fed, c + n)
        else:
            st.diar_segments.append((st.diar_fed, c + n))
        st.diar_front = max(st.diar_front, c + n)
        t0, t1 = st.timeline.time_of(c), st.timeline.time_of(c + n)
        skips = st.diar_skips if kind == "pause" else st.diar_jumps
        skips.append((t0, t1))
        if len(skips) > 5000:
            del skips[:1000]
        self._put(("diar_skip", sid, t0, t1, kind))
        # fusion may treat the pause as covered once the frames before the cut are out
        st.pending_cover.append((st.diar_fed, t1))
        self._release_covers(sid, st)
        return t0, t1

    def _release_covers(self, sid: str, st: StreamState, everything: bool = False) -> None:
        while st.pending_cover and (everything or st.pending_cover[0][0] <= st.diar_emitted):
            _, t = st.pending_cover.popleft()
            self._put(("diar_cover", sid, t))

    @staticmethod
    def diar_to_ring(st: StreamState, d: int) -> int:
        """The ring sample of the diarizer's sample d (the one mapping across skipped pauses)."""
        segs = st.diar_segments
        for d0, r0 in reversed(segs):
            if d0 <= d:
                return r0 + (d - d0)
        d0, r0 = segs[0]
        return r0 + (d - d0)

    def _emit_diar(self, sid: str, st: StreamState, fr: DiarFrames) -> None:
        fs = int(round(fr.frame_s * SR))
        n = fr.probs.shape[0]
        d0, d1 = fr.start_sample, fr.start_sample + n * fs
        pieces: list[tuple[int, np.ndarray]] = []
        segs = st.diar_segments
        if n == 0 or len(segs) == 1:
            pieces.append((self.diar_to_ring(st, d0), fr.probs))
        else:                                       # split where pauses were skipped
            for i, (sd, sr0) in enumerate(segs):
                se = segs[i + 1][0] if i + 1 < len(segs) else None
                a, b = max(d0, sd), d1 if se is None else min(d1, se)
                if b <= a:
                    continue
                ia, ib = (a - d0) // fs, -(-(b - d0) // fs)
                if ib > ia:
                    pieces.append((sr0 + (d0 + ia * fs - sd), fr.probs[ia:ib]))
        front_before = st.diar_front
        for ring0, probs in pieces:
            t0 = st.timeline.time_of(ring0)
            self._put(("diar", sid, DiarFrames(t0=t0, frame_s=fr.frame_s, probs=probs, start_sample=ring0,
                                                spk_base=st.spk_base)))
            st.diar_front = max(st.diar_front, ring0 + probs.shape[0] * fs)
        st.diar_emitted = max(st.diar_emitted, d1)
        if st.pacing is not None and st.diar_front > front_before:
            now = self.clock.seconds()               # session clock, same as the stream timeline
            st.pace_q.append((now, now - st.timeline.time_of(front_before),
                              now - st.timeline.time_of(st.diar_front)))
        while len(segs) >= 2 and segs[1][0] <= st.diar_emitted:
            segs.pop(0)
        self._release_covers(sid, st)

    # ---- pacing (real-time feeds) ------------------------------------------------------------
    def _pace(self, sid: str, st: StreamState) -> None:
        """Every second: collect lag samples, sample the backlog, adapt max_wait, run the watchdog."""
        p = st.pacing
        if p is None:
            return
        while st.pace_q:
            t, stale, lag = st.pace_q.popleft()
            p["stale"].append(stale)
            p["lag"].append(lag)
            if p["adapt"] is not None:
                p["adapt"].add(t, stale)
        if st.diar_done or st.paused or st.blocks_in == 0:
            return
        now = self.clock.seconds()
        # backlog: newest audio received minus speaker evidence (not wall time: a feed that sends
        # nothing for a while is not a slow diarizer)
        newest = min(now, st.timeline.time_of(st.ring.end))
        backlog = max(0.0, newest - st.timeline.time_of(st.diar_front)) * 1000
        p["backlog"].append((round(now, 2), round(backlog, 1)))
        fs = self.fusion.streams.get(sid)
        if fs is None:
            return
        if p["adapt"] is not None:
            v = p["adapt"].update(now)
            if v is not None and v != fs.max_wait_ms:
                log.info("[%s] fusion max_wait %d -> %d ms (diarizer lag p95 over 60 s)", sid, fs.max_wait_ms, v)
                fs.max_wait_ms = v
                p["max_wait"].append((round(now, 2), v))
        if p["dog"] is not None and p["dog"].sample(now, backlog, fs.max_wait_ms):
            self._behind_warning(st, now)
        # no guessing while behind or around a cut (amendment 4; any configuration): words wait for
        # real frames or become SPEAKER_??
        fs.backstop_s = self.max_backlog / SR + 30.0
        fs.set_backlog(backlog)
        # degraded_diarization ends only when the diarizer demonstrably keeps up again
        if st.last_jump is not None and not st.recovered:
            if backlog < self.RECOVER_BACKLOG_MS:
                st.low_since = now if st.low_since is None else st.low_since
            else:
                st.low_since = None
            if now - st.last_jump >= self.RECOVER_NO_JUMP_S and st.low_since is not None \
                    and now - st.low_since >= self.RECOVER_LOW_S:
                st.recovered = True
                st.reset_pending = self.RESET_ON_RECOVERY
                fs.recover()
                st.recoveries.append(round(now, 2))
                log.info("[%s] speaker labels keep up again (no skip-ahead for %.0f s, backlog low for %.0f s)",
                         sid, now - st.last_jump, now - st.low_since)
                if self.speakers is not None:
                    self.speakers.on_recovered(sid)

    RECOVER_NO_JUMP_S = 60.0
    RECOVER_LOW_S = 30.0
    RECOVER_BACKLOG_MS = 2500.0

    # ---- moving the diarizer's model between devices --------------------------------------------
    def _diarizers(self) -> list:
        with self._lock:
            ds = [st.diar for st in self.streams.values() if st.diar is not None] + list(self._diar_pool)
        return list({id(d): d for d in ds}.values())

    def set_diar_device(self, device: str) -> dict:
        """Move speaker labels (the diarizer's model) to the GPU while captions keep running: the
        one-click answer to "speaker labels are falling behind". Who is who carries over (only the
        model session changes). For this session only; `--profile gpu` makes it permanent."""
        if device != "gpu":
            raise ValueError("only device 'gpu' is supported")
        ds = self._diarizers()
        if not ds or not all(hasattr(d, "new_session") for d in ds):
            raise ValueError("the diarizer runs in its own process here: restart with --profile gpu")
        if all(getattr(d, "provider_in_use", "") == "CUDAExecutionProvider" for d in ds):
            return {"device": "gpu", "changed": False}
        info = gpu_free_mb()
        if info is not None and info[0] < DIAR_GPU_MB:
            who = f" (in use by {', '.join(info[1])})" if info[1] else ""
            raise ValueError(f"only {info[0]:.0f} MB GPU memory free, need ~{DIAR_GPU_MB} MB{who}")

        def work():
            try:
                bundles = [(d, d.new_session("cuda")) for d in ds]
                if any(b[2] != "CUDAExecutionProvider" for _, b in bundles):
                    self._notice("Could not move speaker labels to the GPU here; restart with --profile gpu.")
                    return
                for d, b in bundles:
                    d.install(b)
                self.s.diar.provider = "cuda"           # diarizers made later (new feeds) too
                self.s.runtime.profile = "gpu"
                self.power_auto = False                 # pinning / spinning are CPU matters
                self.pins = {**self.pins, "diar": None}
                self._pin_gen += 1
                self._notice("Speaker labels now run on the GPU (this session; start with --profile gpu "
                             "to keep it).")
            except Exception as e:
                log.exception("moving the diarizer to the GPU failed")
                self._notice(f"Could not move speaker labels to the GPU: {_short(e)}")
        threading.Thread(target=work, name="diar-move", daemon=True).start()
        return {"device": "gpu", "changed": True}

    def _check_power(self) -> None:
        """Every 2 s: plugged in / unplugged -> re-pin and rebuild the CPU diarizer's session with
        or without spinning, swapped in between two steps (who is who carries over)."""
        if not self.power_auto or time.monotonic() - self._power_checked < 2.0:
            return
        self._power_checked = time.monotonic()
        from lcf import power
        ac = power.on_ac()
        if ac == self._power:
            return
        self._power = ac
        self.power_events.append((round(self.clock.seconds(), 2), ac))
        pins = cpu_topology.plan(self._diar_cpu_inproc, self.s.diar.pin_cores,
                                 self.s.engine.pin_other_threads, ac=ac)
        from lcf.diar.sortformer import spinning

        def work():
            try:
                spin = spinning(self.s.diar, ac)
                n = 0
                with cpu_topology.thread_affinity(pins["diar"] or self._cpus_at_start):
                    for d in self._diarizers():
                        if hasattr(d, "new_session") and getattr(d, "provider_in_use", "") == "CPUExecutionProvider":
                            d.install(d.new_session("cpu", allow_spinning=spin))
                            n += 1
                if n == 0:
                    return
                self.pins = {**self.pins, "diar": pins["diar"]}
                self._pin_gen += 1
                log.info("power: %s -> diarizer %s, spinning %s (%d session%s rebuilt)",
                         "mains" if ac is not False else "battery",
                         f"pinned to {pins['diar']}" if pins["diar"] else "not pinned",
                         "on" if spin else "off", n, "" if n == 1 else "s")
            except Exception:
                log.exception("switching the diarizer for the power source failed")
        threading.Thread(target=work, name="diar-power", daemon=True).start()

    def _behind_warning(self, st: StreamState, now: float) -> None:
        st.pacing["warnings"].append(round(now, 2))
        on_gpu = getattr(st.diar, "provider_in_use", "") == "CUDAExecutionProvider"
        if on_gpu:
            self._notice("Speaker labels are falling behind (the GPU is busy). Some lines may show an "
                         "unknown speaker until it catches up.")
        else:
            self._notice("Speaker labels are limited: this CPU can't keep up with the audio (on battery "
                         "it runs slower). Some lines show an unknown speaker and saved names are off "
                         "until it catches up. Plug in, or switch speaker labels to the GPU?",
                         action={"op": "set_diar_device", "device": "gpu", "label": "Use the GPU"})

    def _notice(self, text: str, action: dict | None = None) -> None:
        log.warning("%s", text)
        if self.on_notice is not None:
            try:
                if action is not None:
                    self.on_notice(text, action)
                else:
                    self.on_notice(text)
            except Exception:
                log.exception("notice callback failed")
        else:
            self.notices.append(text)

    # ---- main loop -------------------------------------------------------------------------
    @property
    def voice_gate(self) -> bool:
        """[fusion] voice_check is on and the voice model is loaded."""
        return self.speakers is not None and self._fusion_cfg.voice_check == "on"

    def _to_sinks(self, ev) -> None:
        kind = getattr(ev, "type", "")
        if self.speakers is not None and kind in ("commit", "relabel"):
            if kind == "relabel" and self.voice_gate:
                return self._gate_relabel(ev)
            st = self.streams.get(ev.stream_id) if kind == "commit" else None
            if st is not None and not st.local:
                if not self.voice_gate:
                    self.speakers.on_commit(ev)
                elif ev.speaker != UNKNOWN_SPEAKER:
                    if not ev.final:                # undecided: shown without a speaker for now
                        return self._emit_sinks(_unlabelled(ev, pending=True))
                    x = self.audio_for(ev.stream_id, ev.t0, ev.t1)   # copied now: the buffer moves on
                    self.speakers.verify(ev, None if x is None else (ev.t0, x))
                    return
                elif ev.final and self._fusion_cfg.new_voices == "on" \
                        and self._fusion_cfg.new_voice_unlabelled == "on":
                    # shown unlabelled now; may get a new-voice label when checked
                    x = self.audio_for(ev.stream_id, ev.t0, ev.t1)
                    self.speakers.verify(ev, None if x is None else (ev.t0, x))
        self._emit_sinks(ev)

    def _gate_relabel(self, ev) -> None:
        """Voice check on: a line whose speaker changed after it was checked loses its label (its
        check was for the old speaker)."""
        for sid in ev.seg_ids:
            self._gate_relabelled.add(sid)
            c = self._gate_shown.pop(sid, None)
            if c is not None:
                out = _unlabelled(c)
                out.t_emit = round(self.clock.seconds(), 4)
                self._emit_sinks(out)

    def _on_verdict(self, ev, ok: bool, info: dict) -> None:
        if info.get("unlabelled") and not ok:
            return                                      # already shown without a speaker
        if ok and ev.seg_id not in self._gate_relabelled:
            out = ev.model_copy(update={"voice": info})
            if info.get("new_label"):                  # a voice none of the diarizer's labels fit
                lab = info["new_label"]
                out = out.model_copy(update={"speaker": lab, "words": [
                    w.model_copy(update={"speaker": lab, "unsure": None}) for w in out.words]})
            self._gate_shown[ev.seg_id] = out
            while len(self._gate_shown) > 500:
                self._gate_shown.pop(next(iter(self._gate_shown)))
        else:
            out = _unlabelled(ev).model_copy(update={"voice": info})
        out.t_emit = round(self.clock.seconds(), 4)
        self._emit_sinks(out)

    def _emit_sinks(self, ev) -> None:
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
        if st.echo is not None and st.echo.frames:
            detail["echo_muted"] = round(st.echo.echo_frames / st.echo.frames, 3)
        if st.diar is not None and st.diar.step_ms:
            detail["diar_ms"] = round(float(np.median(st.diar.step_ms[-50:])), 1)
        if st.dgate is not None:
            g = st.dgate
            detail.update(diar_skipped_s=round(g.skipped_samples / SR, 2), diar_skip_runs=g.n_skip_runs,
                          diar_steps_skipped=g.skipped_samples // (self.s.diar.chunk_len * 1280))
        if fs is not None and not fs.local:
            detail.update(max_wait_ms=fs.max_wait_ms, skip_overlap_words=fs.n_skip_overlap,
                          skip_overlap_ms=round(fs.skip_overlap_s * 1000, 1), skip_guesses=fs.n_skip_guesses)
        if st.pacing is not None:
            if st.pacing["backlog"]:
                detail["diar_backlog_ms"] = st.pacing["backlog"][-1][1]
            detail["diar_backlog_warnings"] = len(st.pacing["warnings"])
        if st.diar_jumps:
            detail.update(diar_jumps=len(st.diar_jumps), diar_jumped_s=round(sum(b - a for a, b in st.diar_jumps), 2),
                          diar_resets=st.diar_resets)
            detail["degraded_diarization"] = st.last_jump is not None and not st.recovered
        if st.diar_dropped:
            detail["diar_dropped_blocks"] = st.diar_dropped // 320
        state = st.state if st.state in ("starting", "attached", "detached", "paused", "stopped") else "attached"
        if st.paused:
            state = "paused"
        return Status(feed=st.source.label, state=state, lag_ms=round(lag, 1),
                      vram_mb=self.monitor.vram_mb, rss_mb=round(self.monitor.rss_mb, 1),
                      dropped_blocks=st.dropped_samples // 320, detail=detail)

    def run(self, max_seconds: float | None = None) -> None:
        self.monitor.start()
        threads = [threading.Thread(target=self._asr_loop, name="asr", daemon=True)]
        if self._diar_factory is not None or any(st.diar is not None for st in self.streams.values()):
            threads.append(threading.Thread(target=self._diar_loop, name="diar", daemon=True))
        with self._lock:
            self._running = True
            for st in self.streams.values():
                self._start_source(st)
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
                with self._lock:
                    items = list(self.streams.items())
                for sid, st in items:
                    self.fusion.tick(sid, st.timeline.time_of(st.asr_cursor))
                if time.monotonic() - last_status >= 1.0:
                    last_status = time.monotonic()
                    self._check_power()
                    for sid, st in items:
                        self._pace(sid, st)
                    for _, st in items:
                        self._to_sinks(self.status(st))
                done = not self.persistent and all(st.asr_done and st.diar_done for _, st in items)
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
            if self.speakers is not None:
                self.speakers.on_diar(sid, frames)
        elif kind == "diar_skip":
            self.fusion.on_skip(item[1], item[2], item[3], item[4] if len(item) > 4 else "pause")
        elif kind == "diar_recovered":             # experiment hook (forced cuts): recovery, in order
            st = self.streams.get(item[1])
            fs = self.fusion.streams.get(item[1])
            if fs is not None:
                fs.recover()
            if self.speakers is not None:
                self.speakers.on_recovered(item[1])
            if st is not None:
                st.recoveries.append(round(self.clock.seconds(), 2))
        elif kind == "diar_behind":
            st = self.streams.get(item[1])
            if st is not None and st.pacing is not None and st.pacing["dog"] is not None:
                now = self.clock.seconds()
                if st.pacing["dog"].force(now):
                    self._behind_warning(st, now)
        elif kind == "diar_cover":
            self.fusion.on_cover(item[1], item[2])
        elif kind == "verdict":
            self._on_verdict(*item[1:])
        elif kind == "names":
            if not item[1].t_emit:                  # when the names changed (reports, exports)
                item[1].t_emit = round(self.clock.seconds(), 4)
            self._to_sinks(item[1])
        elif kind == "state":
            st = self.streams.get(item[1])
            if st is not None:
                self._to_sinks(self.status(st))
        elif kind in ("asr_done", "diar_done"):
            self._maybe_remove(item[1])

    def _maybe_remove(self, sid: str) -> None:
        """In daemon mode, a detached or finished feed is committed and forgotten once both
        readers are done with it (its events were queued before the *_done markers)."""
        st = self.streams.get(sid)
        if st is None or not (st.asr_done and st.diar_done):
            return
        if not (st.detaching or (self.persistent and st.source.finished)):
            return
        self.fusion.close_stream(sid, st.timeline.time_of(st.asr_cursor))
        if self.speakers is not None:
            self.speakers.forget_stream(sid)
        st.state = "detached" if st.detaching else "stopped"
        self._to_sinks(self.status(st))
        with self._lock:
            self.streams.pop(sid, None)
        log.info("removed feed %s", sid)

    def shutdown(self, threads: list[threading.Thread]) -> None:
        for st in list(self.streams.values()):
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
        if self.speakers is not None:
            self.speakers.flush(30.0, final=True)
            while True:                                # names / voice checks decided during the final flush
                try:
                    self._handle(self._events.get_nowait())
                except queue.Empty:
                    break
            self.speakers.stop()
        diars = {id(d): d for d in [st.diar for st in self.streams.values()] + self._diar_pool if d}
        for d in diars.values():
            if hasattr(d, "close"):
                try:
                    d.close()
                except Exception:
                    log.exception("closing diarizer")
        for s in self.sinks:
            try:
                s.close()
            except Exception:
                log.exception("sink close failed")
