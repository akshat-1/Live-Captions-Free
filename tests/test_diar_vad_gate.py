"""G2b: voice-detector gating for the diarizer.

The key property: when pauses are skipped, every diarizer frame is still mapped to exactly the
audio the diarizer saw for it, so the speaker identifier (which fetches audio by session time)
reads the same samples as without gating. The audio here is the sample index itself (exact in
float32), so "which audio" is directly checkable. Fake models; runs in a few seconds."""
import threading
import time

import numpy as np
import pytest

from lcf.config import FusionCfg, load_settings
from lcf.diar.gating import FRAME, DiarGate, tail_samples
from lcf.engine import Engine
from lcf.fusion.state import FusionStream
from lcf.interfaces import AsrUpdate, AsrWord, AudioBlock, DiarFrames, VadDecision
from lcf.sinks.jsonl import MemorySink

SR = 16000
TAIL = tail_samples(6, 7, 300)                   # 1.42 s


# ---- DiarGate on its own -----------------------------------------------------------------------
def gate_with(speech, total, **kw):
    """Gate fed 32 ms frames of probability 0.9 inside `speech` [(s0, s1) seconds], else 0."""
    g = DiarGate(hangover=4800, preroll=4800, tail=TAIL, min_skip=SR, **kw)
    for i in range(0, int(total * SR) - 511, 512):
        p = 0.9 if any(a * SR <= i < b * SR for a, b in speech) else 0.0
        g.observe(p, i, i + 512)
    return g


def drive(g, end):
    """Run the gate's decisions over [0, end) like the engine does; returns (fed, skipped) lists."""
    cur, fed, feeds, skips = 0, 0, [], []
    while cur < end:
        act, n = g.next_action(cur, fed)
        if act == "skip":
            g.skipped(cur, n)
            skips.append((cur, cur + n))
            cur += n
        elif act == "feed" and n > 0:
            n = min(n, end - cur)
            feeds.append((cur, cur + n))
            cur += n
            fed += n
        else:
            break
    return feeds, skips, cur


def q(sec):
    """First 32 ms voice-detector frame start at or after `sec` (where the gate sees speech start)."""
    return -(-int(sec * SR) // 512) * 512


def covered(intervals, a, b):
    return all(any(x <= i < y for x, y in intervals) for i in range(int(a), int(b), 160))


def test_gate_keeps_preroll_and_tail_and_skips_long_pause():
    g = gate_with([(1, 3), (9, 11)], 14)
    g.finish(14 * SR)
    feeds, skips, cur = drive(g, 14 * SR)
    assert cur == 14 * SR
    # speech + 300 ms before + the tail after are always fed
    assert covered(feeds, q(1) - 4800, 3 * SR + TAIL)
    assert covered(feeds, q(9) - 4800, 11 * SR + TAIL)
    # the 6 s pause is mostly skipped; skips start on whole diarizer frames
    assert sum(b - a for a, b in skips) > 3 * SR
    fed_before = 0
    for a, b in sorted(feeds + skips):
        if (a, b) in skips:
            assert fed_before % FRAME == 0
        else:
            fed_before += b - a


def test_short_pause_is_not_skipped():
    # 0.8 s + 1.42 s tail: nothing between the regions is long enough to skip
    g = gate_with([(1, 3), (3.8 + TAIL / SR, 6)], 7)
    g.finish(7 * SR)
    feeds, skips, _ = drive(g, 7 * SR)
    assert all(b <= 1 * SR - 4800 or a >= 6 * SR for a, b in skips)


def test_open_pause_waits_until_classified():
    g = gate_with([(0, 1)], 2.0)              # silence after 1 s, but only 1 s of it known so far
    _, skips, cur = drive(g, 2 * SR)
    assert skips == []                         # not yet >= min_skip beyond tail + preroll
    assert cur <= 2 * SR


def test_quiet_speech_still_opens_the_diarizer_gate():
    """A probability below the caption gate (0.30) but above 0.12 is speech for the diarizer."""
    g = DiarGate(hangover=4800, preroll=4800, tail=TAIL, min_skip=SR)
    for i in range(0, 8 * SR, 512):
        g.observe(0.2 if 4 * SR <= i < 5 * SR else 0.0, i, i + 512)
    g.finish(8 * SR)
    feeds, _, _ = drive(g, 8 * SR)
    assert covered(feeds, q(4) - 4800, 5 * SR + TAIL)


# ---- engine: mapping, identical audio, no stall ----------------------------------------------
SPEECH = [(0.5, 9.0), (14.0, 22.0), (22.8, 30.0), (36.0, 45.0), (52.0, 59.0)]   # 3 long pauses, 1 short
TOTAL = 60.0


def is_speech(i):
    return any(a * SR <= i < b * SR for a, b in SPEECH)


class IndexSource:
    """Max-speed replay whose audio is its own sample index."""

    def __init__(self, total_s=TOTAL, realtime=False, pace=0.0):
        self.stream_id, self.channel, self.label = "s", "remote", "index"
        self.realtime, self.pace = realtime, pace
        self.total = int(total_s * SR)
        self._done = threading.Event()

    def start(self, on_block, on_state):
        def run():
            on_state("attached", "")
            for i in range(0, self.total, 320):
                on_block(AudioBlock(np.arange(i, i + 320, dtype=np.float32), time.monotonic_ns()))
            self._done.set()
        threading.Thread(target=run, daemon=True).start()

    def stop(self):
        self._done.set()

    @property
    def finished(self):
        return self._done.is_set()


class ScheduleVAD:
    frame_samples, preroll = 512, 0

    def __init__(self, delay=0.0):
        self.on, self.delay = False, delay

    def process(self, frame, start):
        if self.delay:
            time.sleep(self.delay)
        sp = is_speech(start)
        d = VadDecision(is_speech=sp, prob=0.9 if sp else 0.0)
        if sp and not self.on:
            d.started_at = start
        if not sp and self.on:
            d.ended_at = start
        self.on = sp
        return d

    def reset(self):
        self.on = False


class Sess:
    def __init__(self, t0):
        self.t0, self.n = t0, 0

    def accept(self, x):
        self.n += x.shape[0]

    def _w(self):
        return [AsrWord(f"w{i}", self.t0 + i * 0.25, self.t0 + i * 0.25 + 0.2) for i in range(self.n // 4000)]

    def decode(self):
        w = self._w()
        return AsrUpdate(w, max(0, len(w) - 1)) if w else None

    def finish(self):
        w = self._w()
        return AsrUpdate(w, len(w), final=True)

    @property
    def duration_s(self):
        return self.n / SR


class ASR:
    name, languages, chunk_s = "fake", ["en"], 0.16

    def new_session(self, t0, hotwords=None):
        return Sess(t0)


class IndexDiar:
    """Streaming-diarizer stand-in with Sortformer's timing (6-frame chunks, 13 frames of
    look-ahead). Frame j's probs[:, 0] is the value of the first sample the diarizer got for it."""
    frame_s, max_speakers, latency_s = 0.08, 4, 1.04

    def __init__(self, delay=0.0):
        self.delay = delay
        self.reset()

    def reset(self):
        self.buf = np.zeros(0, np.float32)
        self.n, self.next = 0, 0
        self.step_ms = []

    def _run(self, final):
        out = []
        while (self.next + 13) * FRAME <= self.n or (final and self.next * FRAME < self.n):
            if self.delay:
                time.sleep(self.delay)
            k = min(6, -(-(self.n - self.next * FRAME) // FRAME)) if final else 6
            probs = np.zeros((k, 4), np.float32)
            for j in range(k):
                probs[j, 0] = self.buf[(self.next + j) * FRAME]
            out.append(DiarFrames(t0=self.next * 0.08, frame_s=0.08, probs=probs,
                                  start_sample=self.next * FRAME))
            self.next += k
            self.step_ms.append(1.0)
        return out

    def feed(self, x):
        self.buf = np.concatenate([self.buf, x])
        self.n += x.shape[0]
        return self._run(False)

    def flush(self):
        return self._run(True)


def run_engine(gate, src=None, vad_delay=0.0, diar_delay=0.0):
    s = load_settings(diar={"vad_gate": gate, "pin_cores": "off"}, speakers={"enabled": False},
                      vocabulary={"enabled": False}, echo={"enabled": False})
    diar = IndexDiar(diar_delay)
    eng = Engine(s, [src or IndexSource()], [MemorySink()], asr=ASR(),
                 diar_factory=lambda: diar, vad_factory=lambda: ScheduleVAD(vad_delay))
    frames = []
    orig = eng.fusion.on_diar
    eng.fusion.on_diar = lambda sid, fr: (frames.append(fr), orig(sid, fr))
    st = next(iter(eng.streams.values()))
    eng.run(max_seconds=60)
    assert not eng.errors
    assert st.diar_done
    return eng, st, frames, diar


def frame_rows(eng, st, frames):
    """[(ring sample from the frame's session time, value the diarizer saw, audio_for value)]."""
    rows = []
    for fr in frames:
        for j in range(fr.probs.shape[0]):
            t = fr.t0 + j * fr.frame_s
            ring = st.timeline.sample_of(t)
            a = eng.audio_for(st.source.stream_id, t, t + fr.frame_s)
            rows.append((ring, int(fr.probs[j, 0]), None if a is None else int(a[0])))
    return rows


def test_gated_frames_map_to_exactly_the_audio_the_diarizer_saw():
    eng, st, frames, diar = run_engine("on")
    rows = frame_rows(eng, st, frames)
    assert st.dgate.n_skip_runs == 3                   # the 3 long pauses; the 0.8 s one is fed
    for ring, seen, read in rows:
        assert ring == seen                            # session time -> the sample the model got
        assert read == seen                            # ...and the identifier reads that audio
    # every speech frame is there
    have = {r for r, _, _ in rows}
    for a, b in SPEECH:
        for f in range(int(a * SR) // FRAME, int(b * SR) // FRAME):
            assert f * FRAME in have


def test_gated_equals_ungated_on_every_frame_both_have():
    eng_g, st_g, fr_g, _ = run_engine("on")
    eng_u, st_u, fr_u, _ = run_engine("off")
    g = {r[0]: r for r in frame_rows(eng_g, st_g, fr_g)}
    u = {r[0]: r for r in frame_rows(eng_u, st_u, fr_u)}
    assert set(g) <= set(u)
    assert len(u) - len(g) > 6 * SR // FRAME            # pauses really were skipped
    t_g = {st_g.timeline.sample_of(f.t0 + j * 0.08): f.t0 + j * 0.08 for f in fr_g for j in range(f.probs.shape[0])}
    t_u = {st_u.timeline.sample_of(f.t0 + j * 0.08): f.t0 + j * 0.08 for f in fr_u for j in range(f.probs.shape[0])}
    for ring in g:
        assert g[ring] == u[ring]
        assert t_g[ring] == pytest.approx(t_u[ring], abs=1e-9)


def test_skip_counts_and_coverage_events():
    eng, st, frames, diar = run_engine("on")
    fs = eng.fusion.streams[st.source.stream_id]
    skipped = st.dgate.skipped_samples
    assert skipped % FRAME == 0 and skipped > 6 * SR
    assert diar.n + skipped == int(TOTAL * SR)           # every sample fed or skipped, once
    assert fs.n_skip_overlap == 0                        # no word inside a skipped pause
    assert not st.pending_cover                          # all pauses released to the fusion


def test_no_stall_when_asr_runs_far_ahead():
    eng, st, frames, diar = run_engine("on", diar_delay=0.002)   # diarizer slow -> VAD far ahead
    assert diar.n + st.dgate.skipped_samples == int(TOTAL * SR)


def test_no_stall_when_asr_runs_far_behind():
    eng, st, frames, diar = run_engine("on", vad_delay=0.0005)   # VAD slow -> diarizer waits on it
    assert diar.n + st.dgate.skipped_samples == int(TOTAL * SR)


def test_gating_off_feeds_everything():
    eng, st, frames, diar = run_engine("off")
    assert st.dgate is None
    assert diar.n == int(TOTAL * SR)
    rows = frame_rows(eng, st, frames)
    assert all(r == s for r, s, _ in rows)


# ---- fusion: a word inside a skipped pause is counted and never waits forever -------------------
def _stream():
    ev = []
    import itertools
    fs = FusionStream("s", False, FusionCfg(), 4, ev.append, itertools.count(1), allow_guess=False)
    return fs, ev


def test_word_inside_skip_is_counted_and_not_stalled():
    fs, ev = _stream()
    fs.on_diar(DiarFrames(t0=0.0, frame_s=0.08, probs=np.tile([[0.9, 0, 0, 0]], (100, 1)).astype(np.float32)))
    fs.on_skip(10.0, 15.0)
    fs.on_asr("u1", AsrUpdate([AsrWord("lost", 12.0, 12.3)], 1, final=True), now=12.5)
    assert fs.pending                                     # no evidence yet: a replay waits...
    fs.on_cover(15.0)                                     # ...until the pause is released
    fs.tick(16.0)
    assert not fs.pending
    assert fs.n_skip_overlap == 1 and fs.skip_overlap_s == pytest.approx(0.3)


def test_word_placed_before_the_skip_event_is_counted_too():
    fs, ev = _stream()
    fs.on_diar(DiarFrames(t0=0.0, frame_s=0.08, probs=np.tile([[0.9, 0, 0, 0]], (250, 1)).astype(np.float32)))
    fs.on_asr("u1", AsrUpdate([AsrWord("early", 12.0, 12.3)], 1, final=True), now=12.5)
    assert not fs.pending
    fs.on_skip(11.9, 15.0)
    assert fs.n_skip_overlap == 1
    fs.on_skip(11.0, 16.0)                                # not counted twice
    assert fs.n_skip_overlap == 1


def test_replay_feeds_the_diarizer_in_bounded_pieces(monkeypatch):
    """Max-speed replay: one huge read would hand fusion more frames at once than its 120 s speaker
    timeline keeps, pruning frames before their words are labelled (G2b round 2, amendment 7)."""
    monkeypatch.setattr(Engine, "REPLAY_READ", 2 * SR)
    sizes = []
    orig = IndexDiar.feed

    def feed(self, x):
        sizes.append(x.shape[0])
        return orig(self, x)
    monkeypatch.setattr(IndexDiar, "feed", feed)
    eng, st, frames, diar = run_engine("off", diar_delay=0.002)
    assert sizes and max(sizes) <= 2 * SR
    rows = frame_rows(eng, st, frames)
    assert [r[1] for r in rows] == sorted(r[1] for r in rows)
    assert all(ring == seen for ring, seen, _ in rows)
    assert rows[-1][1] >= st.ring.end - 2 * FRAME            # everything reached the diarizer
