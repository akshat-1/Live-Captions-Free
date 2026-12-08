"""G2b round 2: the safeguard for a diarizer that falls behind a live feed (battery, slow CPU).

* skip-ahead past max_backlog_s through the existing cut mapping: no lost blocks, frames still map
  to exactly the audio the diarizer saw;
* words in skipped spans: SPEAKER_?? (flag `unknown`), never a guess; no guessing while behind;
* the warning (with the one-click GPU action) fires at a skip-ahead;
* names are withdrawn after a skip-ahead and come back only under the recovery rule (amendment 4);
* the diarizer's ONNX session can be swapped between steps, state carried over;
* max-speed replays never skip.
"""
import threading
import time

import numpy as np

from lcf.config import FusionCfg, SpeakersCfg, load_settings
from lcf.engine import Engine
from lcf.events import Commit
from lcf.fusion.state import UNKNOWN, FusionStream
from lcf.interfaces import AsrUpdate, AsrWord, AudioBlock, DiarFrames
from lcf.sinks.jsonl import MemorySink
from lcf.speakers.identify import SpeakerIdentifier
from lcf.speakers.store import ProfileStore
from tests.test_diar_vad_gate import ASR, IndexDiar, IndexSource, ScheduleVAD
from tests.test_speakers import FakeEmbedder, World, _names


def talk(w, ident, label, person, t0, dur, seg):
    """Speech in 4 s lines (one commit each), as captions arrive."""
    for i in range(int(dur // 4)):
        w.say(ident, label, person, t0 + 4 * i, 4.0, f"{seg}.{i}")

SR = 16000


class PacedSource(IndexSource):
    """A live feed at real time (audio = sample index)."""

    def __init__(self, total_s):
        super().__init__(total_s=total_s, realtime=True, pace=1.0)

    def start(self, on_block, on_state):
        def run():
            on_state("attached", "")
            t0 = time.monotonic()
            for i in range(0, self.total, 1600):
                wait = t0 + i / SR - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                if self._done.is_set():
                    return
                on_block(AudioBlock(np.arange(i, i + 1600, dtype=np.float32), time.monotonic_ns()))
            self._done.set()
        threading.Thread(target=run, daemon=True).start()


def run_live(total_s=20.0, step_delay=0.6, max_backlog_s=1.5, safeguard="on", src=None):
    s = load_settings(diar={"pin_cores": "off", "safeguard": safeguard, "max_backlog_s": max_backlog_s},
                      speakers={"enabled": False}, vocabulary={"enabled": False}, echo={"enabled": False})
    diar = IndexDiar(step_delay)
    sink = MemorySink()
    eng = Engine(s, [src or PacedSource(total_s)], [sink], asr=ASR(), diar_factory=lambda: diar,
                 vad_factory=lambda: ScheduleVAD())
    notices = []
    eng.on_notice = lambda text, action=None: notices.append((text, action))
    frames = []
    orig = eng.fusion.on_diar
    eng.fusion.on_diar = lambda sid, fr: (frames.append(fr), orig(sid, fr))
    st = next(iter(eng.streams.values()))
    eng.run(max_seconds=120)
    assert not eng.errors
    return eng, st, frames, sink, notices


def test_slow_live_diarizer_skips_ahead_without_losing_blocks_or_guessing():
    eng, st, frames, sink, notices = run_live()
    assert st.diar_jumps, "the diarizer never skipped ahead"
    assert st.diar_dropped == 0 and st.dropped_samples == 0          # lost blocks: hard 0
    # frames after a jump still map to exactly the audio the diarizer saw for them
    for fr in frames:
        for j in range(fr.probs.shape[0]):
            ring = st.timeline.sample_of(fr.t0 + j * fr.frame_s)
            assert abs(ring - int(fr.probs[j, 0])) <= 1
    # backlog stayed bounded: limit + one read (1 s) + the diarizer's look-ahead
    bl = [b for _, b in st.pacing["backlog"]]
    assert max(bl) <= (1.5 + 2.0) * 1000
    # every word overlapping a jump is SPEAKER_?? and flagged, none guessed while behind
    words = {}
    for ev in sink.events:
        if isinstance(ev, Commit):
            for w in ev.words:
                words[(w.t0, w.w)] = w
    jumps = st.diar_jumps
    assert words
    n_unknown = 0
    for w in words.values():
        in_jump = any(a < w.t1 and b > w.t0 for a, b in jumps)
        if in_jump:
            assert w.unknown and w.speaker == UNKNOWN and not w.guessed
            n_unknown += 1
        else:
            assert not w.unknown
    assert n_unknown > 0
    fs = eng.fusion.streams[st.source.stream_id]
    assert fs.n_unknown == n_unknown
    # the warning came with the GPU action
    assert notices and notices[0][1] and notices[0][1]["op"] == "set_diar_device"
    assert st.pacing["warnings"]


def test_safeguard_off_never_skips():
    eng, st, *_ = run_live(total_s=8.0, step_delay=0.6, safeguard="off")
    assert not st.diar_jumps


def test_max_speed_replay_never_skips_ahead():
    s = load_settings(diar={"pin_cores": "off", "max_backlog_s": 0.5}, speakers={"enabled": False},
                      vocabulary={"enabled": False}, echo={"enabled": False})
    diar = IndexDiar(0.002)
    eng = Engine(s, [IndexSource(total_s=30)], [MemorySink()], asr=ASR(), diar_factory=lambda: diar,
                 vad_factory=lambda: ScheduleVAD())
    st = next(iter(eng.streams.values()))
    eng.run(max_seconds=60)
    assert not st.diar_jumps and diar.n == 30 * SR and st.dropped_samples == 0


# ---- fusion -------------------------------------------------------------------------------------
def fusion():
    out = []
    fs = FusionStream("s", False, FusionCfg(max_wait_ms=1000), 4, out.append, iter(range(1, 10 ** 6)))
    return fs, out


def frames(t0, t1, spk=0):
    n = int(round((t1 - t0) / 0.08))
    p = np.zeros((n, 4), np.float32)
    p[:, spk] = 0.9
    return DiarFrames(t0=t0, frame_s=0.08, probs=p)


def words(t0, n, step=0.5):
    return [AsrWord(f"w{i}", t0 + i * step, t0 + i * step + 0.4) for i in range(n)]


def committed(out):
    last = {}
    for e in out:
        if isinstance(e, Commit):
            last[e.seg_id] = e
    return [w for c in last.values() for w in c.words]


def test_words_in_a_jump_are_unknown_in_their_own_line():
    fs, out = fusion()
    fs.on_diar(frames(0, 4, spk=0))                      # speaker 1 until 4 s
    fs.on_skip(4.0, 9.0, "behind")                       # skipped ahead over 4..9 s
    fs.on_cover(9.0)
    fs.on_diar(frames(9, 14, spk=0))
    fs.on_asr("u1", AsrUpdate(words(0.5, 26), 26, final=True), now=14.0)
    fs.flush(14.0)
    ws = committed(out)
    for w in ws:
        if 4.0 < w.t1 and w.t0 < 9.0:
            assert w.unknown and w.speaker == UNKNOWN and not w.guessed
        else:
            assert not w.unknown and w.speaker == "SPEAKER_01"
    lines = {}
    for e in out:
        if isinstance(e, Commit):
            lines[e.seg_id] = e
    assert any(c.speaker == UNKNOWN for c in lines.values())
    assert all(all(w.unknown for w in c.words) for c in lines.values() if c.speaker == UNKNOWN)
    assert fs.n_guessed == 0


def test_no_guess_while_behind_then_unknown_after_the_jump():
    fs, out = fusion()
    fs.on_diar(frames(0, 2))
    fs.set_backlog(4000)                                 # engine: backlog above max_wait -> hold
    fs.on_asr("u1", AsrUpdate(words(2.5, 4), 4, final=True), now=6.0)
    fs.tick(6.0)                                         # 3.5 s past max_wait (1 s): still waiting
    assert fs.n_guessed == 0 and fs.pending
    fs.on_skip(2.0, 5.0, "behind")
    fs.on_cover(5.0)
    fs.tick(6.5)
    assert not fs.pending and fs.n_guessed == 0 and fs.n_unknown == 4


def test_guessed_words_later_skipped_over_become_unknown():
    fs, out = fusion()
    fs.on_diar(frames(0, 2))
    fs.on_asr("u1", AsrUpdate(words(2.5, 2), 2, final=True), now=5.0)
    fs.tick(5.0)
    assert fs.n_guessed == 2                             # not behind yet: normal guesses
    fs.on_skip(2.0, 4.0, "behind")
    ws = committed(out)
    assert ws and all(w.unknown and w.speaker == UNKNOWN for w in ws)


# ---- speaker identifier -------------------------------------------------------------------------
def named_pair(tmp_path, sub):
    w = World()
    ident = SpeakerIdentifier(SpeakersCfg(), FakeEmbedder(), ProfileStore(tmp_path / f"{sub}.db"), w.audio,
                              w.events.append)
    w.say(ident, 0, 1, 0.0, 4.0, "a")
    w.say(ident, 1, 2, 4.0, 4.0, "b")
    ident.flush()
    ident.name("s", "SPEAKER_01", "Ann")
    ident.name("s", "SPEAKER_02", "Bob")
    assert _names(w) == {"SPEAKER_01": "Ann", "SPEAKER_02": "Bob"}
    ident.on_skip_ahead("s", 10.0, 15.0)
    ident.flush()
    assert _names(w) == {}                                # withdrawn at once, user names too
    assert w.events[-1].valid_from == 10.0                # ...from the skipped span on only
    return w, ident


def test_after_skip_ahead_a_label_gets_the_name_of_the_voice_it_now_carries(tmp_path):
    w, ident = named_pair(tmp_path, "x")
    talk(w, ident, 0, 2, 20.0, 16.0, "c")                  # label 1 now carries Bob's voice
    talk(w, ident, 1, 9, 40.0, 16.0, "d")                  # label 2 a stranger
    ident.flush()
    assert _names(w) == {}                                # degraded: no names at all
    ident.on_recovered("s")
    ident.flush()
    assert _names(w) == {"SPEAKER_01": "Bob"}             # never Ann; the stranger stays unnamed
    ident.stop()


def test_after_skip_ahead_a_user_name_comes_back_on_the_recovery_rule(tmp_path):
    w, ident = named_pair(tmp_path, "y")
    ident.on_recovered("s")
    talk(w, ident, 0, 1, 20.0, 16.0, "c")                  # label 1 is Ann again
    ident.flush()
    assert _names(w) == {"SPEAKER_01": "Ann"}
    assert w.events[-1].names["SPEAKER_01"].source == "user"
    assert any(h.get("recovered") for h in ident.history)
    ident.stop()


def test_after_skip_ahead_no_name_from_too_little_speech(tmp_path):
    w, ident = named_pair(tmp_path, "z")
    ident.on_recovered("s")
    w.say(ident, 0, 1, 20.0, 8.0, "c")                   # 8 s < 10 s after the skip
    ident.flush()
    assert _names(w) == {}
    ident.stop()


# ---- swapping the diarizer's session ------------------------------------------------------------
class FakeSess:
    def __init__(self, tag):
        self.tag, self.calls = tag, 0

    def run(self, _outs, feeds, _opts):
        self.calls += 1
        n = feeds["chunk"].shape[1] // 8 + feeds["spkcache"].shape[1] + feeds["fifo"].shape[1]
        return [np.zeros((1, n, 4), np.float32), np.zeros((1, n, 512), np.float32), None]


def test_session_swap_happens_between_steps_and_keeps_state():
    from lcf.diar.sortformer import StreamingSortformer
    d = StreamingSortformer.__new__(StreamingSortformer)
    d.sess, d._run_opts, d.provider_in_use, d.allow_spinning = FakeSess("a"), None, "CPUExecutionProvider", False
    d._next, d.switches, d.step_ms = None, [], []
    d.n_spk, d.chunk_len, d.right_context, d.fifo_len, d.spkcache_len, d.update_period = 4, 6, 7, 188, 188, 144
    from lcf.diar.sortformer import MelFrontend
    d.mel = MelFrontend()
    d.reset()
    d.feed(np.zeros(SR * 3, np.float32))
    assert d.sess.calls > 0
    fifo_before = d.fifo.shape[0]
    b = FakeSess("b")
    d.install((b, None, "CUDAExecutionProvider", None))
    d.feed(np.zeros(SR * 2, np.float32))
    assert d.sess is b and b.calls > 0 and d.provider_in_use == "CUDAExecutionProvider"
    assert d.fifo.shape[0] >= fifo_before                 # streaming state carried over
    assert d.switches and d.switches[0][1] == "CUDAExecutionProvider"


def test_set_diar_device_moves_every_diarizer(monkeypatch):
    import lcf.engine as E
    s = load_settings(diar={"pin_cores": "off"}, speakers={"enabled": False}, vocabulary={"enabled": False},
                      echo={"enabled": False})

    class D(IndexDiar):
        provider_in_use = "CPUExecutionProvider"

        def new_session(self, provider):
            return ("sess", None, "CUDAExecutionProvider" if provider == "cuda" else "CPUExecutionProvider", None)

        def install(self, b):
            self.provider_in_use = b[2]
    d = D()
    eng = Engine(s, [IndexSource(total_s=1)], [MemorySink()], asr=ASR(), diar_factory=lambda: d,
                 vad_factory=lambda: ScheduleVAD())
    msgs = []
    eng.on_notice = lambda text, action=None: msgs.append(text)
    monkeypatch.setattr(E, "gpu_free_mb", lambda: (4000.0, []))
    assert eng.set_diar_device("gpu")["changed"]
    for _ in range(100):
        if msgs:
            break
        time.sleep(0.01)
    assert d.provider_in_use == "CUDAExecutionProvider" and "GPU" in msgs[0]
    monkeypatch.setattr(E, "gpu_free_mb", lambda: (100.0, ["python (pid 1, 5000 MB)"]))
    d.provider_in_use = "CPUExecutionProvider"
    try:
        eng.set_diar_device("gpu")
        raise AssertionError("expected a refusal")
    except ValueError as e:
        assert "100 MB" in str(e)


def test_engine_ends_degraded_diarization_once_the_diarizer_keeps_up(monkeypatch):
    monkeypatch.setattr(Engine, "RECOVER_NO_JUMP_S", 4.0)    # 60 s / 30 s in the product
    monkeypatch.setattr(Engine, "RECOVER_LOW_S", 2.0)
    src = PacedSource(18.0)
    holder = {}
    orig = IndexDiar.__init__

    def init(self, delay=0.0):
        orig(self, delay)
        holder["d"] = self
    monkeypatch.setattr(IndexDiar, "__init__", init)
    threading.Timer(5.0, lambda: setattr(holder["d"], "delay", 0.0)).start()   # plugged in at 5 s
    eng, st, frames, sink, notices = run_live(total_s=18.0, step_delay=0.6, src=src)
    fs = eng.fusion.streams[st.source.stream_id]
    assert st.diar_jumps and st.recoveries and st.recovered and not fs.degraded
    assert all(r - st.diar_jumps[-1][1] >= 4.0 - 1.5 for r in st.recoveries)
    assert fs.n_guessed == 0 and st.dropped_samples == 0 and st.diar_dropped == 0


# ---- amendment 6 (opt-in since amendment 8): restart with fresh labels at a skip-ahead; at recovery ----

def test_timeline_keeps_speakers_of_different_diarizer_restarts_apart():
    from lcf.fusion.aligner import SpeakerTimeline
    tl = SpeakerTimeline(4)
    one = np.zeros((10, 4), np.float32)
    one[:, 0] = 1.0
    tl.add(DiarFrames(t0=0.0, frame_s=0.08, probs=one))                 # speaker 0 before the reset
    tl.add(DiarFrames(t0=0.8, frame_s=0.08, probs=one, spk_base=4))     # "speaker 0" after it
    assert tl.word_speaker(0.1, 0.5).speaker == 0
    assert tl.word_speaker(0.9, 1.3).speaker == 4                       # SPEAKER_05, not SPEAKER_01
    sc, cov = tl.scores(0.0, 1.6)
    assert sc.shape[0] == 8 and sc[0] > 0 and sc[4] > 0


def test_skip_ahead_keeps_labels_and_5_s_by_default():
    assert Engine.RESET_ON_JUMP is False and Engine.RESET_ON_RECOVERY is True
    eng, st, frames, sink, notices = run_live()
    assert st.diar_jumps and st.diar_resets == 0
    assert all(fr.spk_base == 0 for fr in frames)
    for ev in sink.events:
        if isinstance(ev, Commit):
            assert all(w.unknown or w.speaker == "SPEAKER_01" for w in ev.words)
    assert st.diar_dropped == 0 and st.dropped_samples == 0


def test_every_skip_ahead_restarts_the_diarizer_with_fresh_labels(monkeypatch):
    monkeypatch.setattr(Engine, "RESET_ON_JUMP", True)
    eng, st, frames, sink, notices = run_live()
    jumps = st.diar_jumps
    assert jumps and st.diar_resets == len(jumps)
    # frames before a jump keep the old speaker indices (flushed before the restart), frames
    # after it carry the next block of 4
    for fr in frames:
        k = sum(b <= fr.t0 + 1e-6 for a, b in jumps)
        assert fr.spk_base == 4 * k, (fr.t0, fr.spk_base, jumps)
    # no label is used on both sides of a cut
    epochs: dict = {}
    for ev in sink.events:
        if isinstance(ev, Commit):
            for w in ev.words:
                if w.unknown:
                    continue
                k = sum(b <= w.t0 + 1e-6 for a, b in jumps)
                epochs.setdefault(w.speaker, set()).add(k)
                assert eng.fusion.labels.index(ev.stream_id, w.speaker) == 4 * k
    assert len(epochs) >= 2 and all(len(v) == 1 for v in epochs.values())
    assert st.diar_dropped == 0 and st.dropped_samples == 0


def test_recovery_restarts_the_diarizer_once_more(monkeypatch):
    monkeypatch.setattr(Engine, "RECOVER_NO_JUMP_S", 4.0)
    monkeypatch.setattr(Engine, "RECOVER_LOW_S", 2.0)
    holder = {}
    orig = IndexDiar.__init__

    def init(self, delay=0.0):
        orig(self, delay)
        holder["d"] = self
    monkeypatch.setattr(IndexDiar, "__init__", init)
    threading.Timer(5.0, lambda: setattr(holder["d"], "delay", 0.0)).start()
    eng, st, frames, sink, notices = run_live(total_s=18.0, step_delay=0.6, src=PacedSource(18.0))
    fs = eng.fusion.streams[st.source.stream_id]
    assert st.diar_jumps and st.recoveries and not fs.degraded
    assert st.diar_resets == 1                       # no restart at the skip-aheads (amendment 8)
    last = 4
    after = [fr for fr in frames if fr.spk_base == last]
    assert after and min(fr.t0 for fr in after) >= st.recoveries[0] - 1.5
    # the recovery restart skips no audio: frames stay contiguous across it
    for fr in frames:
        for j in range(fr.probs.shape[0]):
            assert abs(st.timeline.sample_of(fr.t0 + j * fr.frame_s) - int(fr.probs[j, 0])) <= 1
    assert fs.n_guessed == 0 and st.dropped_samples == 0 and st.diar_dropped == 0
