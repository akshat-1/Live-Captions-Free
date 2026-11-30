from lcf.events import Commit, Relabel, Status, Tentative, Word, from_json, json_schema, to_json


def test_roundtrip_all_types():
    evs = [
        Tentative(stream_id="s", utt_id="u", text="hi", words=[Word(w="hi", t0=0, t1=0.2)]),
        Commit(stream_id="s", seg_id="g", speaker="SPEAKER_01", speaker_conf=0.9, text="hi",
               words=[Word(w="hi", t0=0, t1=0.2, speaker="SPEAKER_01")], t0=0, t1=0.2),
        Relabel(seg_ids=["g"], old_speaker="SPEAKER_01", new_speaker="SPEAKER_02"),
        Status(feed="f", state="attached", lag_ms=12.5),
    ]
    for e in evs:
        raw = to_json(e)
        assert '"schema":"lcf.v1"' in raw
        back = from_json(raw)
        assert type(back) is type(e) and back == e


def test_unknown_fields_are_ignored():
    raw = '{"schema":"lcf.v1","type":"relabel","seg_ids":["a"],"old_speaker":"x","new_speaker":"y","future":1}'
    assert isinstance(from_json(raw), Relabel)


def test_schema_export_mentions_every_event():
    s = str(json_schema())
    for name in ("Activity", "Tentative", "Commit", "Relabel", "Status"):
        assert name in s


def test_activity_roundtrip():
    from lcf.events import Activity
    e = Activity(stream_id="mic", utt_id="m1", state="start", t_speech=1.25, speaker_hint="You")
    assert from_json(to_json(e)) == e
