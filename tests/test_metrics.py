from lcf.bench.metrics import RefTurn, feedback_latency
from lcf.events import Activity, Tentative, Word


def act(state, t_emit, t_speech):
    return Activity(stream_id="r", utt_id="u", state=state, t_speech=t_speech, t_emit=t_emit)


def tent(t_emit, t0):
    return Tentative(stream_id="r", utt_id="u", text="hi", words=[Word(w="hi", t0=t0, t1=t0 + 0.2)],
                     t_emit=t_emit)


def test_feedback_is_marker_or_text_whichever_first():
    turns = [RefTurn(10.0, 11.0, "A"), RefTurn(20.0, 21.0, "B")]
    ev = [act("start", 10.15, 10.05), tent(10.7, 10.2), act("end", 11.5, 11.2),
          tent(20.6, 20.1)]                                   # 2nd onset: no marker, only text
    r = feedback_latency(ev, turns, to_session=lambda t: t)
    assert r["n"] == 2 and abs(r["p50"] - (0.15 + 0.6) / 2) < 1e-6


def test_marker_already_showing_counts_as_zero():
    turns = [RefTurn(10.0, 11.0, "A"), RefTurn(12.5, 13.0, "B")]   # gap 1.5 s -> new onset
    ev = [act("start", 9.0, 8.9)]                              # gate still open at both onsets
    r = feedback_latency(ev, turns, to_session=lambda t: t)
    assert r["marker_already_showing"] == 2 and r["max"] == 0.0


def test_attribution_blocks_maps_each_restart_block_one_to_one():
    from lcf.bench.metrics import FinalWord, RefTurn, attribution, attribution_blocks
    turns = [RefTurn(0, 10, "A"), RefTurn(10, 20, "B"), RefTurn(20, 30, "A"), RefTurn(30, 40, "B")]
    def w(t, spk, unknown=False):
        return FinalWord("x", t, t + 0.2, spk, "s", 0.0, unknown=unknown)
    words = [w(1, "SPEAKER_01"), w(11, "SPEAKER_02"),             # block 0: A=01, B=02
             w(21, "SPEAKER_06"), w(31, "SPEAKER_05"),            # block 1, after a restart: A=06, B=05
             w(32, "SPEAKER_05"), w(33, "SPEAKER_06"),            # 06 also says one of B's words: wrong
             w(34, "SPEAKER_??", unknown=True)]
    plain = attribution(words, turns, lambda t: t)
    blk = attribution_blocks(words, turns, lambda t: t)
    assert blk["blocks"] == 2 and blk["words_unknown"] == 1 and blk["words_scored"] == 7
    assert abs(blk["accuracy_labelled"] - 5 / 6) < 1e-9          # only the one mixed word is wrong
    assert plain["accuracy_labelled"] < blk["accuracy_labelled"]  # one-to-one over 4 labels can't map both blocks
    one = [x for x in words if x.speaker in ("SPEAKER_01", "SPEAKER_02")]
    assert attribution_blocks(one, turns, lambda t: t)["accuracy_labelled"] == attribution(one, turns, lambda t: t)["accuracy_labelled"]
