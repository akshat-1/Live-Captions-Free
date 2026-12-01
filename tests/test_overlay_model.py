"""What the floating bar shows, from daemon events (no Qt needed)."""
from lcf.overlay.model import CaptionModel, short_speaker, speaker_color


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


def _model():
    c = Clock()
    m = CaptionModel(max_lines=2, linger_s=8.0, max_chars=40, clock=c)
    m.connected = True
    m.on_event({"type": "feeds", "feeds": [{"stream_id": "tab", "label": "tab: Video", "local": False,
                                             "state": "attached"}]})
    return m, c


def test_marker_then_live_text_then_lines():
    m, c = _model()
    m.on_event({"type": "activity", "stream_id": "tab", "utt_id": "u1", "state": "start", "t_speech": 1})
    assert [r.kind for r in m.rows()] == ["speaking"]
    m.on_event({"type": "tentative", "stream_id": "tab", "utt_id": "u1", "text": "hello the"})
    assert [(r.kind, r.text) for r in m.rows()] == [("live", "hello the")]   # marker replaced by words
    m.on_event({"type": "commit", "stream_id": "tab", "seg_id": "s1", "speaker": "SPEAKER_02", "text": "hello there"})
    m.on_event({"type": "tentative", "stream_id": "tab", "utt_id": "u1", "text": ""})
    rows = m.rows()
    assert rows[0].kind == "line" and rows[0].speaker == "SPEAKER_02" and rows[0].color == speaker_color("SPEAKER_02")
    m.on_event({"type": "commit", "stream_id": "tab", "seg_id": "s1", "speaker": "SPEAKER_02", "text": "hello there friend"})
    assert [r.text for r in m.rows() if r.kind == "line"] == ["hello there friend"]   # upsert, not a new line


def test_only_last_lines_relabel_and_linger():
    m, c = _model()
    for i in range(4):
        m.on_event({"type": "commit", "stream_id": "tab", "seg_id": f"s{i}", "speaker": "SPEAKER_01", "text": f"line {i}"})
    assert [r.text for r in m.rows()] == ["line 2", "line 3"]
    m.on_event({"type": "relabel", "seg_ids": ["s3"], "old_speaker": "SPEAKER_01", "new_speaker": "SPEAKER_03"})
    assert m.rows()[-1].speaker == "SPEAKER_03"
    c.t = 9.0                                          # quiet for longer than linger_s
    assert m.rows() == []


def test_long_text_is_clipped_at_a_word():
    m, c = _model()
    m.on_event({"type": "commit", "stream_id": "tab", "seg_id": "s", "speaker": "You",
                "text": "one two three four five six seven eight nine ten eleven twelve"})
    t = m.rows()[0].text
    assert t.startswith("…") and len(t) <= 41 and t.endswith("twelve") and not t[1:].startswith(" ")


def test_chip_and_names():
    m, c = _model()
    assert "Video" in m.chip()
    m.on_event({"type": "status", "feed": "tab: Video", "state": "attached", "lag_ms": 2500, "detail": {"stream": "tab"}})
    assert "2.5 s behind" in m.chip()
    m.connected = False
    assert "offline" in m.chip()
    assert short_speaker("SPEAKER_03") == "Speaker 3" and short_speaker("You") == "You"
    assert speaker_color("You") != speaker_color("SPEAKER_01")
