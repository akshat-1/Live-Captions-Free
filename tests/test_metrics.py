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
