"""Naming speakers and recognising them after a restart (fake voice model: the 'voice' is encoded
in the audio value, so each speaker has a distinct, stable fingerprint)."""
import numpy as np

from lcf.config import SpeakersCfg
from lcf.events import Commit, Word
from lcf.interfaces import DiarFrames
from lcf.speakers.identify import SpeakerIdentifier
from lcf.speakers.store import ProfileStore

SR = 16000
VOICES = {1: 0.1, 2: 0.2, 3: 0.3, 9: 0.9}          # person -> audio value


class FakeEmbedder:
    dim = 16

    def embed(self, x):
        v = np.zeros(self.dim, np.float32)
        v[int(round(float(np.median(x)) * 10))] = 1.0
        v += 0.05                                    # a little shared component: realistic cosine < 1
        return v / np.linalg.norm(v)


class World:
    """One stream: who talks when (for the audio) and diarizer frames (labels by arrival order)."""

    def __init__(self):
        self.turns = []                              # (t0, t1, person)
        self.events = []

    def audio(self, sid, t0, t1):
        for a, b, p in self.turns:
            if a <= t0 and t1 <= b:
                return np.full(int((t1 - t0) * SR), VOICES[p], np.float32)
        return None

    def say(self, ident, label_idx, person, t0, dur, seg, overlap_with=None, sid="s"):
        self.turns.append((t0, t0 + dur, person))
        n = int(dur / 0.08) + 1
        probs = np.zeros((n, 4), np.float32)
        probs[:, label_idx] = 0.9
        if overlap_with is not None:
            probs[:, overlap_with] = 0.8
        ident.on_diar(sid, DiarFrames(t0, 0.08, probs))
        words = [Word(w=f"w{i}", t0=t0 + i * 0.5, t1=t0 + i * 0.5 + 0.45) for i in range(int(dur / 0.5))]
        ident.on_commit(Commit(stream_id=sid, seg_id=seg, speaker=f"SPEAKER_{label_idx + 1:02d}",
                               speaker_conf=0.9, text=" ".join(w.w for w in words), words=words,
                               t0=words[0].t0, t1=words[-1].t1))


def _ident(tmp_path, world):
    store = ProfileStore(tmp_path / "v.db")
    return SpeakerIdentifier(SpeakersCfg(), FakeEmbedder(), store, world.audio, world.events.append), store


def _names(world, sid="s"):
    last = [e for e in world.events if e.stream_id == sid]
    return {k: v.name for k, v in last[-1].names.items()} if last else {}


def test_name_then_recognise_after_restart(tmp_path):
    w = World()
    ident, store = _ident(tmp_path, w)
    w.say(ident, 0, 1, 0.0, 4.0, "a")               # person 1 talks 4 s as SPEAKER_01
    w.say(ident, 1, 2, 5.0, 4.0, "b")               # person 2 as SPEAKER_02
    ident.flush()
    assert ident.name("s", "SPEAKER_01", "Alex")["voice_known"]
    assert ident.name("s", "SPEAKER_02", "Bea")["voice_known"]
    ident.stop(); store.close()

    w2 = World()                                     # restart, new meeting: labels in another order
    ident2, store2 = _ident(tmp_path, w2)
    w2.say(ident2, 0, 2, 0.0, 3.5, "x")             # person 2 now arrives first
    w2.say(ident2, 1, 1, 4.0, 3.5, "y")
    ident2.flush()
    assert _names(w2) == {"SPEAKER_01": "Bea", "SPEAKER_02": "Alex"}
    assert all(h["clean_s"] <= 3.6 for h in ident2.history)     # within ~3 s of clean speech
    ident2.stop()


def test_overlap_is_never_learned_and_strangers_stay_unnamed(tmp_path):
    w = World()
    ident, store = _ident(tmp_path, w)
    w.say(ident, 0, 1, 0.0, 4.0, "a")
    ident.flush()
    ident.name("s", "SPEAKER_01", "Alex")
    w.say(ident, 1, 9, 5.0, 8.0, "b", overlap_with=0)  # stranger, but always overlapped: ignored
    ident.flush()
    assert ident.streams["s"].clusters["SPEAKER_02"].clean_s == 0.0
    w.say(ident, 2, 9, 14.0, 8.0, "c")               # stranger alone: heard, but not named
    ident.flush()
    assert ident.streams["s"].clusters["SPEAKER_03"].n_emb >= 1
    assert _names(w) == {"SPEAKER_01": "Alex"}
    ident.stop()


def test_one_person_per_stream_and_unname(tmp_path):
    w = World()
    ident, _ = _ident(tmp_path, w)
    w.say(ident, 0, 1, 0.0, 4.0, "a")
    w.say(ident, 1, 2, 5.0, 4.0, "b")
    ident.flush()
    ident.name("s", "SPEAKER_01", "Alex")
    ident.name("s", "SPEAKER_02", "alex")            # same person (case-insensitive): moves the name
    assert _names(w) == {"SPEAKER_02": "Alex"}
    ident.name("s", "SPEAKER_02", "")                # empty: back to "Speaker 2"
    assert _names(w) == {}
    ident.stop()


def test_store_running_mean_is_bounded(tmp_path):
    store = ProfileStore(tmp_path / "v.db", max_weight=3)
    a = np.zeros(4, np.float32); a[0] = 1
    b = np.zeros(4, np.float32); b[1] = 1
    p = store.create("X", a)
    for _ in range(10):
        store.update(p.profile_id, a)
    store.update(p.profile_id, b)                    # one new sample moves it a bounded amount
    c = store.get(p.profile_id).centroid
    assert 0.2 < c[1] / c[0] < 0.5
    assert store.match(a)[0].profile_id == p.profile_id
    assert store.forget(p.profile_id) and store.match(a)[0] is None


def test_vocabulary_cleaning_and_hotwords(tmp_path):
    from lcf.asr import vocabulary as V
    terms = V.save(["Akshat", " akshat ", "", "# comment", "Grafana  Cloud", "a/b", "x" * 99], tmp_path / "v.txt")
    assert terms == ["Akshat", "Grafana Cloud", "a b"]
    assert V.load(tmp_path / "v.txt") == terms
    hw = V.hotwords(["Akshat", "kubernetes"]).split("/")
    assert hw == ["Akshat", "akshat", "kubernetes", "Kubernetes"]
    assert V.hotwords([]) is None
    d = tmp_path / "m"; d.mkdir(); (d / "tokens.txt").write_text("<unk> 0\n▁t 1\nin 2\n")
    assert V.ensure_bpe_vocab(d).read_text().splitlines() == ["<unk>\t0", "▁t\t-1", "in\t-2"]


def test_name_follows_when_the_diarizer_reuses_a_label(tmp_path):
    w = World()
    ident, store = _ident(tmp_path, w)
    w.say(ident, 0, 1, 0.0, 4.0, "a"); w.say(ident, 1, 2, 5.0, 4.0, "b")
    ident.flush()
    ident.name("s", "SPEAKER_01", "Alex"); ident.name("s", "SPEAKER_02", "Bea")
    ident.stop(); store.close()

    w2 = World()
    ident2, _ = _ident(tmp_path, w2)
    w2.say(ident2, 0, 1, 0.0, 3.5, "x")              # Alex as SPEAKER_01: recognised
    ident2.flush()
    assert _names(w2) == {"SPEAKER_01": "Alex"}
    t = 4.0
    for i in range(6):                               # then Bea talks under the same label (diarizer mix-up)
        w2.say(ident2, 0, 2, t, 6.5, f"y{i}"); t += 7.0
    ident2.flush()
    assert _names(w2) == {"SPEAKER_01": "Bea"}       # name dropped, then the label re-recognised
    ident2.stop()


def test_a_second_source_with_session_wide_labels_is_still_recognised(tmp_path):
    """Labels are unique across sources (fusion's SessionLabels): the second feed's first voice is
    SPEAKER_03, index 0 of its own diarizer. The identifier must find that index, or it would never
    learn (or recognise) anyone on a second source."""
    from lcf.fusion.aligner import SessionLabels
    labels = SessionLabels()
    for i in range(2):
        labels.label("feed1", i)                       # SPEAKER_01, SPEAKER_02 on the first source
    w = World()
    store = ProfileStore(tmp_path / "v.db")
    ident = SpeakerIdentifier(SpeakersCfg(), FakeEmbedder(), store, w.audio, w.events.append, labels=labels)
    w.say(ident, 0, 1, 0.0, 4.0, "a", sid="feed1")
    ident.flush()
    ident.name("feed1", "SPEAKER_01", "Alex")
    lab = labels.label("feed2", 0)                     # the next source's first voice
    assert lab == "SPEAKER_03"
    # person 1 again, on the second source, diarizer index 0 there
    w.turns.append((10.0, 16.0, 1))
    n = int(6.0 / 0.08) + 1
    probs = np.zeros((n, 4), np.float32)
    probs[:, 0] = 0.9
    ident.on_diar("feed2", DiarFrames(10.0, 0.08, probs))
    words = [Word(w=f"w{i}", t0=10.0 + i * 0.5, t1=10.0 + i * 0.5 + 0.45) for i in range(12)]
    ident.on_commit(Commit(stream_id="feed2", seg_id="b", speaker=lab, speaker_conf=0.9, text="x",
                           words=words, t0=words[0].t0, t1=words[-1].t1))
    ident.flush()
    assert _names(w, "feed2") == {"SPEAKER_03": "Alex"}
    ident.stop(); store.close()


def _line(w, ident, sid, label_idx, person, t0, dur, seg, verify=True):
    """A finished line: frames for its label, audio of `person` (who may not be the label's voice)."""
    w.turns.append((t0, t0 + dur, person))
    n = int(dur / 0.08) + 1
    probs = np.zeros((n, 4), np.float32)
    probs[:, label_idx] = 0.9
    ident.on_diar(sid, DiarFrames(t0, 0.08, probs))
    words = [Word(w=f"w{i}", t0=t0 + i * 0.5, t1=t0 + i * 0.5 + 0.45) for i in range(int(dur / 0.5))]
    c = Commit(stream_id=sid, seg_id=seg, speaker=f"SPEAKER_{label_idx + 1:02d}", speaker_conf=0.9,
               text=" ".join(x.w for x in words), words=words, t0=words[0].t0, t1=words[-1].t1, final=True)
    (ident.verify if verify else ident.on_commit)(c)


def test_voice_check_rejects_a_line_whose_voice_is_another_labels(tmp_path):
    """Two voices the diarizer mixes up: a line labelled SPEAKER_01 but spoken by SPEAKER_02's
    person loses its label; lines of the right person keep it; lines too short to check, or of a
    label without 6 s of known voice, pass on the word cut-off alone."""
    from lcf.config import FusionCfg
    w = World()
    verdicts = []
    store = ProfileStore(tmp_path / "v.db")
    ident = SpeakerIdentifier(SpeakersCfg(), FakeEmbedder(), store, w.audio, w.events.append,
                              on_verdict=lambda ev, ok, info: verdicts.append((ev.seg_id, ok, info)),
                              vcfg=FusionCfg(voice_check="on"))
    _line(w, ident, "s", 0, 1, 0.0, 4.0, "a")            # label 1 = person 1, not yet 6 s known
    _line(w, ident, "s", 0, 1, 5.0, 4.0, "b")
    _line(w, ident, "s", 1, 2, 10.0, 4.0, "c")           # label 2 = person 2
    _line(w, ident, "s", 1, 2, 15.0, 4.0, "d")
    _line(w, ident, "s", 0, 1, 20.0, 4.0, "e")           # person 1 under label 1: right
    _line(w, ident, "s", 0, 2, 25.0, 4.0, "f")           # person 2 under label 1: wrong
    _line(w, ident, "s", 0, 2, 30.0, 1.0, "g")           # wrong, but too short to check
    ident.flush(final=True)
    v = {seg: (ok, info) for seg, ok, info in verdicts}
    assert v["a"][0] and not v["a"][1]["checked"]        # label not known for 6 s yet
    assert v["e"][0] and v["e"][1]["checked"] and v["e"][1]["own"] > v["e"][1]["next"]
    assert not v["f"][0] and v["f"][1]["checked"] and v["f"][1]["next"] > v["f"][1]["own"]
    assert v["g"][0] and not v["g"][1]["checked"]        # judged by the word cut-off alone
    assert ident.n_voice_rejected == 1
    # the rejected line taught label 1 nothing: it still sounds like person 1
    cl = ident.streams["s"].clusters["SPEAKER_01"]
    assert float(np.dot(cl.centroid, FakeEmbedder().embed(np.full(SR, VOICES[1], np.float32)))) > 0.9
    ident.stop(); store.close()


def test_a_line_waiting_for_frames_is_still_decided_at_the_end(tmp_path):
    w = World()
    verdicts = []
    store = ProfileStore(tmp_path / "v.db")
    ident = SpeakerIdentifier(SpeakersCfg(), FakeEmbedder(), store, w.audio, w.events.append,
                              on_verdict=lambda ev, ok, info: verdicts.append((ev.seg_id, ok)))
    words = [Word(w="x", t0=1.0, t1=1.4)]
    ident.verify(Commit(stream_id="s", seg_id="late", speaker="SPEAKER_01", speaker_conf=0.9, text="x",
                        words=words, t0=1.0, t1=1.4, final=True))     # no diarizer frames ever arrive
    ident.flush()
    assert verdicts == []
    ident.flush(final=True)
    assert verdicts == [("late", True)]
    ident.stop(); store.close()


def test_new_voice_gets_its_own_label_and_a_label_in_doubt_withholds_short_lines(tmp_path):
    """[fusion] voice_doubt + new_voices: a fifth person squeezed into label 1 by the diarizer is not
    shown as label 1; their first line is a candidate (unlabelled), the second confirms a new label;
    meanwhile label 1 is in doubt, so its lines too short to check are unlabelled until a line of
    label 1 passes the check again."""
    from lcf.config import FusionCfg
    from lcf.fusion.aligner import SessionLabels
    w = World()
    verdicts = {}
    store = ProfileStore(tmp_path / "v.db")
    labels = SessionLabels()
    for i in range(4):
        labels.label("s", i)                              # SPEAKER_01..04 = diarizer 0..3
    ident = SpeakerIdentifier(SpeakersCfg(), FakeEmbedder(), store, w.audio, w.events.append, labels=labels,
                              on_verdict=lambda ev, ok, info: verdicts.__setitem__(ev.seg_id, (ok, info)),
                              vcfg=FusionCfg(voice_check="on", voice_doubt="on", new_voices="on"))
    _line(w, ident, "s", 0, 1, 0.0, 4.0, "a")
    _line(w, ident, "s", 0, 1, 5.0, 4.0, "b")
    _line(w, ident, "s", 1, 2, 10.0, 4.0, "c")
    _line(w, ident, "s", 1, 2, 15.0, 4.0, "d")
    _line(w, ident, "s", 0, 3, 20.0, 4.0, "h")            # person 3 as label 1: candidate
    _line(w, ident, "s", 0, 3, 25.0, 1.0, "i")            # too short to check, label 1 in doubt
    _line(w, ident, "s", 1, 3, 30.0, 4.0, "j")            # person 3 again (as label 2): confirmed
    _line(w, ident, "s", 0, 1, 35.0, 4.0, "k")            # person 1 as label 1: passes, doubt over
    _line(w, ident, "s", 0, 1, 40.0, 1.0, "l")            # short: judged by the cut-off again
    ident.flush(final=True)
    assert verdicts["h"][0] is False and verdicts["h"][1]["new_voice"] and verdicts["h"][1]["new_label"] is None
    assert verdicts["i"][0] is False and verdicts["i"][1]["doubt"]
    assert verdicts["j"][0] is True and verdicts["j"][1]["new_label"] == "SPEAKER_05"
    assert verdicts["k"][0] is True and not verdicts["k"][1].get("new_voice")
    assert verdicts["l"][0] is True and not verdicts["l"][1].get("doubt")
    assert labels.label("s", 4) == "SPEAKER_06"           # the new label's number is never reused
    # person 3 taught neither label 1 nor label 2
    for lab, person in (("SPEAKER_01", 1), ("SPEAKER_02", 2)):
        cl = ident.streams["s"].clusters[lab]
        assert float(np.dot(cl.centroid, FakeEmbedder().embed(np.full(SR, VOICES[person], np.float32)))) > 0.9
    ident.stop(); store.close()


def test_new_voice_among_lines_the_cut_off_left_unlabelled(tmp_path):
    """(e): a new person spread by the diarizer over two numbers (0.5 + 0.4, so the cut-off left
    the lines unlabelled) gets a new label on the second line; a known person's unlabelled line,
    and two people talking at once, never do."""
    from lcf.config import FusionCfg
    from lcf.fusion.aligner import SessionLabels
    w = World()
    verdicts = {}
    store = ProfileStore(tmp_path / "v.db")
    labels = SessionLabels()
    for i in range(4):
        labels.label("s", i)
    ident = SpeakerIdentifier(SpeakersCfg(), FakeEmbedder(), store, w.audio, w.events.append, labels=labels,
                              on_verdict=lambda ev, ok, info: verdicts.__setitem__(ev.seg_id, (ok, info)),
                              vcfg=FusionCfg(voice_check="on", new_voices="on", new_voice_unlabelled="on"))
    _line(w, ident, "s", 0, 1, 0.0, 4.0, "a")
    _line(w, ident, "s", 0, 1, 5.0, 4.0, "b")
    _line(w, ident, "s", 1, 2, 10.0, 4.0, "c")
    _line(w, ident, "s", 1, 2, 15.0, 4.0, "d")

    def unlabelled(person, t0, seg, probs_row):
        w.turns.append((t0, t0 + 4.0, person))
        probs = np.tile(np.array(probs_row, np.float32), (int(4.0 / 0.08) + 1, 1))
        ident.on_diar("s", DiarFrames(t0, 0.08, probs))
        words = [Word(w=f"w{i}", t0=t0 + i * 0.5, t1=t0 + i * 0.5 + 0.45, unsure=True) for i in range(8)]
        ident.verify(Commit(stream_id="s", seg_id=seg, speaker="SPEAKER_??", speaker_conf=0.0, text="x",
                            words=words, t0=words[0].t0, t1=words[-1].t1, final=True))
    unlabelled(3, 20.0, "u1", [0.5, 0.4, 0, 0])           # new person, spread: candidate
    unlabelled(3, 25.0, "u2", [0.4, 0.5, 0, 0])           # same voice: confirmed
    unlabelled(1, 30.0, "u3", [0.5, 0.4, 0, 0])           # known person: stays unlabelled
    unlabelled(9, 35.0, "u4", [0.9, 0.9, 0, 0])           # two at once: not single-voice speech
    ident.flush(final=True)
    assert verdicts["u1"][0] is False and verdicts["u1"][1]["new_voice"]
    assert verdicts["u2"][0] is True and verdicts["u2"][1]["new_label"] == "SPEAKER_05"
    assert verdicts["u3"][0] is False and verdicts["u3"][1]["checked"] and not verdicts["u3"][1].get("new_voice")
    assert verdicts["u4"][0] is False and not verdicts["u4"][1]["checked"]
    ident.stop(); store.close()
