import numpy as np

from lcf.config import FusionCfg
from lcf.events import Commit, Relabel, Tentative
from lcf.fusion.aligner import SpeakerTimeline
from lcf.fusion.state import Fusion
from lcf.interfaces import AsrUpdate, AsrWord, DiarFrames

FS = 0.08


def frames(turns, t_end, n_spk=4, t0=0.0):
    """turns: list of (t0, t1, speaker_index) -> DiarFrames covering [t0, t_end)."""
    n = int(round((t_end - t0) / FS))
    p = np.zeros((n, n_spk), np.float32)
    for a, b, s in turns:
        p[int(round((a - t0) / FS)):int(round((b - t0) / FS)), s] = 0.95
    return DiarFrames(t0=t0, frame_s=FS, probs=p)


def words(spec):
    """spec: list of (word, t0, t1)."""
    return [AsrWord(w, a, b) for w, a, b in spec]


def make(cfg=None):
    out = []
    f = Fusion(cfg or FusionCfg(), 4, out.append, clock=lambda: 0.0)
    return f, out


def final_lines(events):
    last = {}
    for e in events:
        if isinstance(e, Commit):
            last[e.seg_id] = e
        elif isinstance(e, Relabel):
            for s in e.seg_ids:
                last[s] = last[s].model_copy(update={"speaker": e.new_speaker})
    return [(c.speaker, c.text) for c in last.values()]


def test_aligner_picks_max_overlap_and_flags_overlap():
    tl = SpeakerTimeline(4)
    tl.add(frames([(0, 1.0, 0), (0.8, 2.0, 1)], 2.0))
    assert tl.word_speaker(0.1, 0.5).speaker == 0
    assert tl.word_speaker(1.2, 1.6).speaker == 1
    ws = tl.word_speaker(0.82, 0.98)
    assert ws.overlap


def test_two_speakers_get_two_lines():
    f, out = make()
    f.on_diar("r", frames([(0, 1.6, 0), (2.6, 4.0, 1)], 5.0))
    f.on_asr("r", "u1", AsrUpdate(words(
        [("hello", 0.1, 0.5), ("there", 0.6, 1.0), ("friend", 1.0, 1.5)]), 3, final=True), now=1.6)
    f.on_asr("r", "u2", AsrUpdate(words([("hi", 2.7, 3.0), ("back", 3.1, 3.6)]), 2, final=True), now=3.7)
    f.tick("r", 5.0)
    assert final_lines(out) == [("SPEAKER_01", "hello there friend"), ("SPEAKER_02", "hi back")]


def test_words_wait_for_diarization_then_commit():
    f, out = make()
    f.on_asr("r", "u1", AsrUpdate(words([("a", 0.0, 0.3), ("b", 0.3, 0.6)]), 1), now=0.7)
    assert not any(isinstance(e, Commit) for e in out)              # no diarization yet
    assert any(isinstance(e, Tentative) and e.text == "a b" for e in out)
    f.on_diar("r", frames([(0, 1.0, 0)], 1.0))
    f.tick("r", 1.0)
    commits = [e for e in out if isinstance(e, Commit)]
    assert commits and commits[-1].text == "a" and commits[-1].speaker == "SPEAKER_01"
    tent = [e for e in out if isinstance(e, Tentative)][-1]
    assert tent.text == "b"                                          # only the uncommitted tail


def test_hysteresis_suppresses_short_flicker():
    f, out = make()
    # speaker 0 talks continuously; the diarizer blips to speaker 1 for 160 ms in the middle
    f.on_diar("r", frames([(0, 1.0, 0), (1.0, 1.16, 1), (1.16, 2.5, 0)], 3.0))
    ws = [("w%d" % i, 0.2 * i, 0.2 * i + 0.18) for i in range(12)]
    f.on_asr("r", "u1", AsrUpdate(words(ws), 12, final=True), now=2.5)
    f.tick("r", 3.0)
    lines = final_lines(out)
    assert len(lines) == 1 and lines[0][0] == "SPEAKER_01"
    assert f.streams["r"].n_flicker_suppressed >= 1


def test_real_switch_inside_a_run_is_accepted():
    f, out = make()
    f.on_diar("r", frames([(0, 1.2, 0), (1.2, 3.0, 1)], 3.0))
    ws = [("w%d" % i, 0.2 * i, 0.2 * i + 0.18) for i in range(14)]   # no pauses
    f.on_asr("r", "u1", AsrUpdate(words(ws), 14, final=True), now=3.0)
    f.tick("r", 3.5)
    assert [s for s, _ in final_lines(out)] == ["SPEAKER_01", "SPEAKER_02"]


def test_guess_after_timeout_then_relabel():
    cfg = FusionCfg(max_wait_ms=500)
    f, out = make(cfg)
    f.on_diar("r", frames([(0, 1.0, 1)], 1.0))                    # earlier speech: speaker 1
    f.on_asr("r", "u1", AsrUpdate(words([("x", 0.1, 0.5)]), 1, final=True), now=0.6)
    f.tick("r", 2.0)
    # new utterance; diarizer is late, so after max_wait the word is guessed (inherits the running
    # speaker: diarizer index 1, the first heard on this feed -> SPEAKER_01)
    f.on_asr("r", "u2", AsrUpdate(words([("late", 3.0, 3.4), ("word", 3.4, 3.8)]), 2, final=True), now=3.9)
    f.tick("r", 4.5)
    commits = [e for e in out if isinstance(e, Commit)]
    assert commits[-1].text == "late word" and commits[-1].speaker == "SPEAKER_01"
    # diarizer catches up and says it was speaker index 2 (the second voice) -> relabel
    f.on_diar("r", frames([(3.0, 3.9, 2)], 4.5, t0=1.0))
    f.tick("r", 4.6)
    rel = [e for e in out if isinstance(e, Relabel)]
    assert rel and rel[-1].new_speaker == "SPEAKER_02"


def test_mic_stream_is_always_you_and_immediate():
    f, out = make()
    f.on_asr("mic", "m1", AsrUpdate(words([("yes", 0.0, 0.3), ("ok", 0.4, 0.6)]), 1), now=0.7, local=True)
    c = [e for e in out if isinstance(e, Commit)]
    assert c and c[-1].speaker == "You" and c[-1].text == "yes"


def test_pause_starts_a_new_line_same_speaker():
    f, out = make()
    f.on_diar("r", frames([(0, 4.0, 0)], 4.0))
    f.on_asr("r", "u1", AsrUpdate(words([("one", 0.0, 0.4)]), 1, final=True), now=0.5)
    f.on_asr("r", "u2", AsrUpdate(words([("two", 2.0, 2.4)]), 1, final=True), now=2.5)
    f.tick("r", 4.0)
    assert final_lines(out) == [("SPEAKER_01", "one"), ("SPEAKER_01", "two")]


def test_committed_text_never_changes_and_seq_increases():
    f, out = make()
    f.on_diar("r", frames([(0, 3.0, 0)], 3.0))
    f.on_asr("r", "u1", AsrUpdate(words([("a", 0.0, 0.3)]), 0), now=0.3)
    f.on_asr("r", "u1", AsrUpdate(words([("a", 0.0, 0.3), ("b", 0.3, 0.6)]), 1), now=0.7)
    f.on_asr("r", "u1", AsrUpdate(words([("a", 0.0, 0.3), ("b", 0.3, 0.6), ("c", 0.6, 0.9)]), 3, final=True), now=1.0)
    f.tick("r", 3.0)
    commits = [e for e in out if isinstance(e, Commit)]
    for prev, nxt in zip(commits, commits[1:]):
        assert nxt.text.startswith(prev.text)
    seqs = [e.seq for e in out]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert [e for e in out if isinstance(e, Tentative)][-1].text == ""   # tentative cleared at the end


def test_replay_mode_waits_for_a_slow_diarizer_instead_of_guessing():
    # regression: in max-speed replays the ASR raced ahead of a CPU diarizer, so almost every word
    # was "guessed" with the running speaker and accuracy collapsed (cluster run, 2026-11-30)
    out = []
    f = Fusion(FusionCfg(), 4, out.append, clock=lambda: 0.0)
    f.stream("r", allow_guess=False)
    f.on_asr("r", "u1", AsrUpdate(words([("a", 0.1, 0.5), ("b", 0.6, 1.0)]), 2, final=True), now=1.1)
    f.on_asr("r", "u2", AsrUpdate(words([("c", 2.1, 2.5), ("d", 2.6, 3.0)]), 2, final=True), now=3.1)
    f.tick("r", 60.0)                                   # ASR is a minute ahead; diarizer silent
    assert not any(isinstance(e, Commit) for e in out)
    f.on_diar("r", frames([(0, 1.2, 0), (2.0, 3.2, 1)], 4.0))
    f.tick("r", 60.0)
    assert final_lines(out) == [("SPEAKER_01", "a b"), ("SPEAKER_02", "c d")]
    assert f.streams["r"].n_guessed == 0


def test_flush_still_commits_in_replay_mode_without_diarization():
    out = []
    f = Fusion(FusionCfg(), 4, out.append, clock=lambda: 0.0)
    f.stream("r", allow_guess=False)
    f.on_asr("r", "u1", AsrUpdate(words([("x", 0.1, 0.5)]), 1, final=True), now=1.0)
    f.flush(1.0)
    assert [t for _, t in final_lines(out)] == ["x"]


def test_guessed_line_is_relabelled_long_after_the_5s_window():
    # live mode: diarizer stalls for ~20 s; guessed lines must still be corrected when it recovers
    cfg = FusionCfg(max_wait_ms=500)
    f, out = make(cfg)
    f.on_diar("r", frames([(0, 1.0, 0)], 1.0))
    f.on_asr("r", "u1", AsrUpdate(words([("hi", 0.1, 0.5)]), 1, final=True), now=0.6)
    f.tick("r", 1.2)
    f.on_asr("r", "u2", AsrUpdate(words([("late", 3.0, 3.4)]), 1, final=True), now=3.5)
    f.tick("r", 4.5)                                   # guessed as SPEAKER_01 (running speaker)
    for k in range(10):                                # 20 s of further (guessed) speech
        t = 6.0 + 2 * k
        f.on_asr("r", f"u{3 + k}", AsrUpdate(words([("w", t, t + 0.3)]), 1, final=True), now=t + 0.4)
        f.tick("r", t + 1.5)
    assert f.streams["r"].n_guessed >= 10
    f.on_diar("r", frames([(3.0, 3.6, 2)], 26.0, t0=1.0))   # diarizer finally covers 1..26 s
    f.tick("r", 26.5)
    rel = [e for e in out if isinstance(e, Relabel)]
    assert any(r.new_speaker == "SPEAKER_02" for r in rel)      # index 2: the second voice heard


def test_activity_marker_hint_only_for_the_microphone():
    from lcf.events import Activity
    f, out = make()
    f.on_activity("r", "u1", "start", 1.0)
    f.on_activity("mic", "m1", "start", 1.0, local=True)
    acts = [e for e in out if isinstance(e, Activity)]
    assert [(a.stream_id, a.speaker_hint) for a in acts] == [("r", None), ("mic", "You")]


def test_a_word_fully_covered_by_frames_is_not_a_guess_when_the_margin_after_it_times_out():
    # frames reach 1.0 s: the word [0.6, 0.9] is covered, but not word end + wait_after_word (1.2 s),
    # and the utterance goes on. At max_wait the speaker comes from real evidence: not a guess.
    f, out = make(FusionCfg(max_wait_ms=500))
    f.on_diar("r", frames([(0, 1.0, 2)], 1.0))
    f.on_asr("r", "u1", AsrUpdate(words([("covered", 0.6, 0.9), ("more", 1.3, 1.6)]), 1), now=1.0)
    f.tick("r", 1.5)
    w = [w for e in out if isinstance(e, Commit) for w in e.words if w.w == "covered"]
    assert w and w[0].guessed is False and w[0].speaker == "SPEAKER_01"   # index 2, first heard
    assert f.streams["r"].n_guessed == 0


def test_a_live_feed_holds_guesses_from_its_first_word():
    from lcf.engine import Engine
    from tests.test_safeguard import ASR, IndexDiar, PacedSource, ScheduleVAD
    from lcf.config import load_settings
    s = load_settings(diar={"pin_cores": "off"}, speakers={"enabled": False})
    eng = Engine(s, [PacedSource(2.0)], [], asr=ASR(), diar_factory=lambda: IndexDiar(0.0),
                 vad_factory=lambda: ScheduleVAD())
    assert all(fs.paced for fs in eng.fusion.streams.values())


def test_speakers_of_different_sources_never_share_a_label():
    """The live case (2026-12-09): switching between a TV show and a lecture made a new feed each
    time, and each feed's first voice was SPEAKER_01 - the lecturer and a character looked like the
    same person. Numbers are now handed out once per engine run and never reused by another feed,
    not even when the same app is attached again (its diarizer starts afresh)."""
    f, out = make()
    seen: dict[str, set] = {}
    for sid in ("app", "app-2", "app", "app-3"):           # "app" again after it was removed
        f.on_diar(sid, frames([(0, 1.6, 0), (2.6, 4.0, 1)], 5.0))
        f.on_asr(sid, "u1", AsrUpdate(words([("hello", 0.1, 0.5), ("there", 0.6, 1.0)]), 2, final=True), now=1.6)
        f.on_asr(sid, "u2", AsrUpdate(words([("hi", 2.7, 3.0), ("back", 3.1, 3.6)]), 2, final=True), now=3.7)
        f.tick(sid, 5.0)
        f.close_stream(sid, 6.0)
        labels = {c.speaker for c in out if isinstance(c, Commit) and c.stream_id == sid} - \
            set().union(*seen.values()) if seen else {c.speaker for c in out if isinstance(c, Commit)}
        assert len(labels) == 2, labels                     # two new labels for this feed's two voices
        for other in seen.values():
            assert not labels & other
        seen[f"{sid}#{len(seen)}"] = labels
    assert sorted(set().union(*seen.values())) == [f"SPEAKER_{i:02d}" for i in range(1, 9)]
