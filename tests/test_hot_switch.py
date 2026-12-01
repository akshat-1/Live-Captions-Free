"""Hot-switching: feeds attach / detach / pause while the engine keeps running, models are reused.
Uses tiny fake models so it runs in about a second."""
import threading
import time

import numpy as np

from lcf.config import load_settings
from lcf.engine import Engine
from lcf.events import Commit, Status
from lcf.interfaces import AsrUpdate, AsrWord, AudioBlock, DiarFrames, VadDecision
from lcf.sinks.jsonl import MemorySink

SR = 16000


class FakeSource:
    """Live feed sending 20 ms blocks of constant 'speech' until stopped."""

    def __init__(self, sid, channel="remote"):
        self.stream_id, self.channel, self.label, self.realtime = sid, channel, f"fake {sid}", True
        self._stop = threading.Event()
        self.blocks = 0

    def start(self, on_block, on_state):
        def run():
            on_state("attached", "")
            while not self._stop.is_set():
                on_block(AudioBlock(np.full(320, 0.1, np.float32), time.monotonic_ns()))
                self.blocks += 1
                time.sleep(0.004)          # ~5x real time, still "live"
        threading.Thread(target=run, daemon=True).start()

    def stop(self):
        self._stop.set()

    @property
    def finished(self):
        return self._stop.is_set()


class FakeVAD:
    """Speech for 0.5 s, silence for 0.5 s, repeating (in samples)."""
    frame_samples = 512
    preroll = 0

    def __init__(self):
        self.on = False

    def process(self, frame, start):
        speech = (start // 8000) % 2 == 0
        d = VadDecision(is_speech=speech)
        if speech and not self.on:
            d.started_at = start
        if not speech and self.on:
            d.ended_at = start
        self.on = speech
        return d

    def reset(self):
        self.on = False


class FakeSession:
    def __init__(self, t0):
        self.t0, self.n = t0, 0

    def accept(self, x):
        self.n += x.shape[0]

    def _words(self):
        k = self.n // 4000
        return [AsrWord(f"w{i}", self.t0 + i * 0.25, self.t0 + i * 0.25 + 0.2) for i in range(k)]

    def decode(self):
        w = self._words()
        return AsrUpdate(w, max(0, len(w) - 1)) if w else None

    def finish(self):
        w = self._words()
        return AsrUpdate(w, len(w), final=True)

    @property
    def duration_s(self):
        return self.n / SR


class FakeASR:
    name, languages, chunk_s = "fake", ["en"], 0.16

    def new_session(self, t0, hotwords=None):
        return FakeSession(t0)


class FakeDiar:
    max_speakers, frame_s, latency_s = 4, 0.08, 0.0
    made = 0

    def __init__(self):
        FakeDiar.made += 1
        self.n = 0
        self.resets = 0
        self.step_ms = [1.0]

    def feed(self, x, start_time=0.0):
        out = []
        self.n += x.shape[0]
        while self.n >= 1280:
            self.n -= 1280
            p = np.zeros((1, 4), np.float32); p[0, 0] = 0.9
            out.append(DiarFrames(0.0, 0.08, p, start_sample=getattr(self, "pos", 0)))
            self.pos = getattr(self, "pos", 0) + 1280
        return out

    def flush(self):
        return []

    def reset(self):
        self.n, self.pos = 0, 0
        self.resets += 1


def _engine(mem):
    s = load_settings()
    return Engine(s, [], [mem], asr=FakeASR(), diar_factory=FakeDiar, vad_factory=FakeVAD,
                  persistent=True)


def _wait(cond, timeout=5.0):
    t = time.monotonic()
    while not cond():
        if time.monotonic() - t > timeout:
            return False
        time.sleep(0.02)
    return True


def test_attach_switch_detach_reuses_models():
    FakeDiar.made = 0
    mem = MemorySink()
    eng = _engine(mem)
    assert FakeDiar.made == 1                       # loaded at start, before any feed
    th = threading.Thread(target=eng.run, daemon=True)
    th.start()
    try:
        a = eng.attach(FakeSource("tab"))
        assert _wait(lambda: any(isinstance(e, Commit) and e.stream_id == a for e in mem.events))
        t_switch = time.monotonic()
        eng.detach(a)
        b = eng.attach(FakeSource("app"))
        assert _wait(lambda: a not in eng.streams)  # old feed committed and removed
        assert _wait(lambda: any(isinstance(e, Commit) and e.stream_id == b for e in mem.events))
        assert time.monotonic() - t_switch < 3.0
        assert FakeDiar.made <= 2                   # diarizer handed over, not reloaded each time
        # same name again gets a fresh id (old lines in the log stay unambiguous)
        eng.detach(b)
        c = eng.attach(FakeSource("tab"))
        assert c != a and c.startswith("tab")
        assert _wait(lambda: b not in eng.streams)
        assert FakeDiar.made <= 2
        detached = [e for e in mem.events if isinstance(e, Status) and e.state == "detached"]
        assert {d.detail["stream"] for d in detached} >= {a, b}
        assert not eng.errors
    finally:
        eng.stop()
        th.join(5)
    assert not th.is_alive()


def test_pause_drops_audio_and_resume_continues():
    mem = MemorySink()
    eng = _engine(mem)
    th = threading.Thread(target=eng.run, daemon=True)
    th.start()
    try:
        a = eng.attach(FakeSource("tab"))
        assert _wait(lambda: eng.streams[a].blocks_in > 50)
        eng.set_paused(True)
        time.sleep(0.1)
        n = eng.streams[a].blocks_in
        time.sleep(0.3)
        assert eng.streams[a].blocks_in == n        # nothing enters while paused
        assert eng.feeds()[0]["state"] == "paused"
        assert _wait(lambda: any(isinstance(e, Status) and e.state == "paused" for e in mem.events))
        eng.set_paused(False)
        assert _wait(lambda: eng.streams[a].blocks_in > n + 20)
        assert not eng.errors
    finally:
        eng.stop()
        th.join(5)


def test_daemon_idles_with_no_feeds():
    mem = MemorySink()
    eng = _engine(mem)
    th = threading.Thread(target=eng.run, daemon=True)
    th.start()
    time.sleep(0.5)
    assert th.is_alive()                            # persistent: no feeds is not "finished"
    eng.stop()
    th.join(5)
    assert not th.is_alive() and not eng.errors
