from rich.console import Console

from lcf.events import Activity, Tentative, Word
from lcf.sinks.console import ConsoleSink


def render(sink) -> str:
    c = Console(width=100, record=True)
    c.print(sink._render())
    return c.export_text()


def test_speaking_marker_then_words_then_cleared():
    s = ConsoleSink(live=False)
    s.emit(Activity(stream_id="r", utt_id="u1", state="start", t_speech=1.0))
    assert "… speaking" in render(s)
    s.emit(Tentative(stream_id="r", utt_id="u1", text="hello there", words=[Word(w="hello", t0=1, t1=1.3)]))
    out = render(s)
    assert "hello there" in out and "speaking" not in out
    s.emit(Tentative(stream_id="r", utt_id="u1", text="", words=[]))
    s.emit(Activity(stream_id="r", utt_id="u1", state="end", t_speech=2.0))
    assert "speaking" not in render(s)


def test_mic_marker_shows_you():
    s = ConsoleSink(live=False)
    s.emit(Activity(stream_id="mic", utt_id="m1", state="start", t_speech=1.0, speaker_hint="You"))
    assert "You … speaking" in render(s)
