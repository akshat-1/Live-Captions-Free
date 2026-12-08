"""G2b round 2, amendment 4: no guessing around cuts, degraded_diarization and its exit rule.

Deterministic: fusion and the speaker identifier driven directly with simulated diarizer output.
Every word must get real speaker evidence or SPEAKER_??; guessed speakers, wrong names and strangers
named stay 0.
"""
import itertools

import numpy as np

from lcf.config import FusionCfg, SpeakersCfg
from lcf.events import Commit, SpeakerNames
from lcf.fusion.state import UNKNOWN, FusionStream
from lcf.interfaces import AsrUpdate, AsrWord, DiarFrames
from lcf.names import NameHistory
from lcf.speakers.identify import SpeakerIdentifier
from lcf.speakers.store import ProfileStore
from tests.test_speakers import FakeEmbedder, World, _names


def talk(w, ident, label, person, t0, dur, seg):
    """Speech in 4 s lines (one commit each), as captions arrive."""
    for i in range(int(dur // 4)):
        w.say(ident, label, person, t0 + 4 * i, 4.0, f"{seg}.{i}")

FR = 0.08


def fusion(max_wait_ms=1000):
    out = []
    fs = FusionStream("s", False, FusionCfg(max_wait_ms=max_wait_ms), 4, out.append, itertools.count(1))
    return fs, out


def frames(t0, t1, spk):
    n = int(round((t1 - t0) / FR))
    p = np.zeros((n, 4), np.float32)
    p[:, spk] = 0.9
    return DiarFrames(t0=t0, frame_s=FR, probs=p)


def final_words(out):
    last = {}
    for e in out:
        if isinstance(e, Commit):
            last[e.seg_id] = e
    return {(w.t0, w.w): w for c in last.values() for w in c.words}


def one_cut(word_t0, word_t1):
    """Speaker 1 until the cut at 4 s, skipped ahead over 4..9 s, speaker 2 after it; held."""
    fs, out = fusion()
    fs.set_backlog(12000)                                 # far behind: hold
    fs.on_diar(frames(0, 4, 0))
    fs.on_skip(4.0, 9.0, "behind")
    fs.on_cover(9.0)
    fs.on_diar(frames(9, 14, 1))
    fs.on_asr("u", AsrUpdate([AsrWord("x", word_t0, word_t1)], 1, final=True), now=14.0)
    for t in np.arange(14.0, 20.0, 0.5):
        fs.tick(float(t))
    ws = list(final_words(out).values())
    assert len(ws) == 1 and fs.n_guessed == 0 and not ws[0].guessed
    return ws[0], fs.labels.index("s", ws[0].speaker)       # the word, the diarizer index behind its label


def test_word_ending_just_before_a_cut_gets_real_evidence():
    w, idx = one_cut(3.55, 3.99)
    assert idx == 0 and not w.unknown


def test_word_spanning_a_cut_is_unknown():
    w, _ = one_cut(3.8, 4.3)
    assert w.speaker == UNKNOWN and w.unknown


def test_word_just_after_a_cut_gets_real_evidence():
    w, idx = one_cut(9.0, 9.4)
    assert idx == 1 and not w.unknown


def test_hold_is_not_released_just_because_the_backlog_fell():
    fs, out = fusion()
    fs.on_diar(frames(0, 4, 0))
    fs.on_asr("u", AsrUpdate([AsrWord("a", 3.0, 3.4), AsrWord("b", 4.5, 4.9)], 2, final=True), now=5.0)
    fs.set_backlog(12000)
    fs.on_skip(4.0, 9.0, "behind")                        # cover for 4..9 not released yet
    fs.set_backlog(500)                                   # backlog fell right after the skip
    assert fs.hold
    fs.tick(16.0)                                         # "b" waited 11 s: still no guess
    assert fs.n_guessed == 0


def run_sim(slow_from=20.0, slow_until=90.0, end=170.0, speed=0.5, max_backlog=10.0, turn_s=7.0, lag=1.1):
    """A live feed whose diarizer keeps up (output `lag` s behind, like Sortformer's look-ahead), runs
    at `speed` x real time from `slow_from` to `slow_until` (battery), then keeps up again. Engine
    logic replicated: skip-ahead past max_backlog (keeping the last 1 s), backlog to fusion every
    second, recovery after 60 s without a skip and 30 s with the backlog < 2.5 s. max_wait 2.5 s."""
    fs, out = fusion(2500)
    fs.backstop_s = max_backlog + 30
    truth = lambda t: int(t // turn_s) % 2                # noqa: E731
    words = [AsrWord(f"w{i}", i * 0.5, i * 0.5 + 0.4) for i in range(int(end / 0.5) - 4)]
    front, emitted, wi, last_jump, low_since, recovered = 0.0, 0.0, 0, None, None, []
    jumps = []
    for k in range(int(end * 10)):
        t = k / 10
        rate = speed if slow_from <= t < slow_until else 3.0
        front = min(front + rate * 0.1, t - lag) if t > lag else front
        while emitted + 0.48 <= front + 1e-9:            # 0.48 s diarizer steps
            for j in range(6):
                a = round(emitted + j * FR, 3)
                fs.on_diar(frames(a, a + FR, truth(a)))
            emitted = round(emitted + 0.48, 3)
        front = max(front, emitted)
        if t - emitted > max_backlog:                     # safeguard: skip ahead
            b = round((t - 1.0) // FR * FR, 3)
            fs.on_skip(emitted, b, "behind")
            fs.on_cover(b)
            jumps.append((emitted, b))
            emitted = front = b
            last_jump, low_since = t, None
        while wi < len(words) and words[wi].t1 + 0.3 <= t:
            fs.on_asr(f"u{wi}", AsrUpdate([words[wi]], 1, final=True), now=t)
            wi += 1
        if k % 10 == 0:
            backlog = (t - emitted) * 1000
            fs.set_backlog(backlog)
            if last_jump is not None and fs.degraded:
                low_since = (low_since or t) if backlog < 2500 else None
                if t - last_jump >= 60 and low_since is not None and t - low_since >= 30:
                    fs.recover()
                    recovered.append(t)
        fs.tick(t)
    held_at_end = fs.hold
    fs.flush(end)
    return fs, final_words(out), jumps, recovered, truth, held_at_end


def test_cuts_every_20_s_then_recovery_never_guess():
    fs, ws, jumps, recovered, truth, held = run_sim()
    assert len(jumps) >= 3 and all(b2 - b1 < 25 for (_, b1), (_, b2) in zip(jumps, jumps[1:]))
    assert recovered and not fs.degraded and not held     # the diarizer kept up again
    assert fs.n_guessed == 0
    n_unknown = 0
    for w in ws.values():
        assert not w.guessed
        if any(a < w.t1 and b > w.t0 for a, b in jumps):
            assert w.unknown and w.speaker == UNKNOWN
            n_unknown += 1
        else:
            assert not w.unknown and w.speaker == f"SPEAKER_{truth(w.t0) + 1:02d}", (w.t0, w.speaker)
    assert n_unknown > 0
    late = [w for w in ws.values() if w.t0 > recovered[0]]
    assert late and not any(w.unknown for w in late)


# ---- names ------------------------------------------------------------------------------------
def ident_with_ann_and_bob(tmp_path):
    w = World()
    ident = SpeakerIdentifier(SpeakersCfg(), FakeEmbedder(), ProfileStore(tmp_path / "v.db"), w.audio,
                              w.events.append)
    w.say(ident, 0, 1, 0.0, 4.0, "a")
    w.say(ident, 1, 2, 4.0, 4.0, "b")
    ident.flush()
    ident.name("s", "SPEAKER_01", "Ann")
    ident.name("s", "SPEAKER_02", "Bob")
    return w, ident


def shown(w):
    """Every (label, name) the identifier showed."""
    return {(lab, n.name) for e in w.events if isinstance(e, SpeakerNames) for lab, n in e.names.items()}


def test_repeated_cuts_no_names_and_none_carried_through_a_reused_label(tmp_path):
    w, ident = ident_with_ann_and_bob(tmp_path)
    before = shown(w)
    t, seg = 20.0, 0
    for k in range(5):                                    # a cut every 20 s
        ident.on_skip_ahead("s", t - 10.0, t)
        person = 2 if k % 2 == 0 else 9                   # label 1 now Bob, or a stranger
        talk(w, ident, 0, person, t, 16.0, f"c{seg}")
        seg += 1
        t += 20.0
    ident.flush()
    assert shown(w) == before                             # nothing named while degraded
    assert _names(w) == {}
    ident.stop()


def test_recovery_needs_two_agreeing_fingerprints_and_10_s(tmp_path):
    w, ident = ident_with_ann_and_bob(tmp_path)
    ident.on_skip_ahead("s", 10.0, 15.0)
    ident.on_recovered("s")
    w.say(ident, 0, 2, 20.0, 4.0, "c")                    # one fingerprint of Bob...
    w.say(ident, 0, 1, 25.0, 8.0, "d")                    # ...one of Ann: they disagree
    ident.flush()
    assert _names(w) == {}
    ident.stop()


def test_speech_from_before_the_cut_is_not_evidence(tmp_path):
    w, ident = ident_with_ann_and_bob(tmp_path)
    ident.on_skip_ahead("s", 10.0, 30.0)
    ident.on_recovered("s")
    talk(w, ident, 0, 1, 12.0, 16.0, "c")                   # committed after the skip, spoken before the cut
    ident.flush()
    assert _names(w) == {}
    ident.stop()


def test_recovery_names_only_later_lines(tmp_path):
    w, ident = ident_with_ann_and_bob(tmp_path)
    ident.on_skip_ahead("s", 10.0, 15.0)
    talk(w, ident, 0, 2, 20.0, 16.0, "c")                   # Bob on label 1, while degraded
    ident.flush()
    ident.on_recovered("s")
    ident.flush()
    h = NameHistory()
    for e in w.events:
        if isinstance(e, SpeakerNames):
            h.apply(e.stream_id, {k: v.name for k, v in e.names.items()}, e.valid_from)
    assert h.name("s", "SPEAKER_01", 2.0) == "Ann"        # before the cut: as it was shown
    assert h.name("s", "SPEAKER_01", 12.0) is None        # the skipped span and after: no name...
    assert h.name("s", "SPEAKER_01", 30.0) is None        # ...including lines before the recovery
    assert h.name("s", "SPEAKER_01", 40.0) == "Bob"       # from the recovery on
    ident.stop()


def test_names_history_whole_stream_and_from_a_time():
    h = NameHistory()
    h.apply("s", {"SPEAKER_01": "Ann"}, None)
    assert h.name("s", "SPEAKER_01", 0.0) == "Ann"
    h.apply("s", {}, 10.0)
    h.apply("s", {"SPEAKER_01": "Bob"}, 40.0)
    assert [h.name("s", "SPEAKER_01", t) for t in (5.0, 20.0, 50.0)] == ["Ann", None, "Bob"]
    assert h.name("s", "SPEAKER_01") == "Bob"
    h.apply("s", {"SPEAKER_01": "Cy"}, None)              # a whole-stream mapping replaces all
    assert h.name("s", "SPEAKER_01", 5.0) == "Cy"


def test_after_recovery_a_name_goes_at_the_first_fingerprint_that_misses(tmp_path):
    w, ident = ident_with_ann_and_bob(tmp_path)
    ident.on_skip_ahead("s", 10.0, 15.0)
    ident.on_recovered("s")
    talk(w, ident, 0, 2, 20.0, 16.0, "c")                 # label 1 = Bob: named again
    ident.flush()
    assert _names(w) == {"SPEAKER_01": "Bob"}
    talk(w, ident, 0, 1, 36.0, 16.0, "d")                 # the diarizer mixes Ann into label 1
    ident.flush()
    assert _names(w) == {}                                # gone at the first miss
    assert getattr(ident, "n_bar_drops", 0) == 1
    ident.stop()
