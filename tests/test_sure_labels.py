"""Sure labels (docs/manual/sure-labels-gate.md): with [fusion] sure_share set, a word keeps its
speaker only when that speaker clearly holds the evidence; everything else is shown without a
speaker (SPEAKER_??, flag `unsure`), and labelled lines never contain an unsure word."""
import numpy as np

from lcf.bench import metrics as M
from lcf.config import FusionCfg
from lcf.events import Commit
from lcf.fusion.state import Fusion
from lcf.interfaces import AsrUpdate, AsrWord, DiarFrames

FS = 0.08


def frames(turns, t_end, n_spk=4):
    """turns: (t0, t1, {speaker: probability})."""
    p = np.zeros((int(round(t_end / FS)), n_spk), np.float32)
    for a, b, spk in turns:
        for s, v in spk.items():
            p[int(round(a / FS)):int(round(b / FS)), s] = v
    return DiarFrames(t0=0.0, frame_s=FS, probs=p)


def run(turns, spec, sure=0.8, t_end=None):
    out = []
    f = Fusion(FusionCfg(sure_share=sure), 4, out.append, clock=lambda: 0.0)
    t_end = t_end or spec[-1][2] + 2
    f.on_diar("r", frames(turns, t_end))
    f.on_asr("r", "u1", AsrUpdate([AsrWord(w, a, b) for w, a, b in spec], len(spec), final=True), now=t_end)
    f.tick("r", t_end)
    last = {}
    for e in out:
        if isinstance(e, Commit):
            last[e.seg_id] = e
    return list(last.values()), f.streams["r"]


SPEC = [(f"w{i}", 0.25 * i, 0.25 * i + 0.2) for i in range(12)]          # 0.0 .. 2.95 s


def test_off_by_default_every_word_gets_the_best_speaker():
    lines, _ = run([(0, 3.2, {0: 0.5, 1: 0.45})], SPEC, sure=0.0)
    assert [c.speaker for c in lines] == ["SPEAKER_01"]
    assert all(w.unsure is None for c in lines for w in c.words)


def test_a_clear_speaker_is_labelled():
    lines, st = run([(0, 3.2, {0: 0.95})], SPEC)
    assert [c.speaker for c in lines] == ["SPEAKER_01"] and st.n_unsure == 0
    assert all(w.share == 1.0 and not w.unsure for w in lines[0].words)


def test_two_voices_the_model_cannot_tell_apart_get_no_label():
    # both speakers about equally active the whole time (the live TV case: shares 0.3-0.7)
    lines, st = run([(0, 3.2, {0: 0.6, 1: 0.5})], SPEC)
    assert [c.speaker for c in lines] == ["SPEAKER_??"]
    assert all(w.unsure and w.speaker == "SPEAKER_??" for w in lines[0].words)
    assert st.n_unsure == len(SPEC)


def test_only_the_unclear_middle_loses_its_label():
    # speaker 1 clear, then a muddled second, then speaker 1 clear again
    lines, _ = run([(0, 1.0, {0: 0.95}), (1.0, 2.0, {0: 0.5, 1: 0.5}), (2.0, 3.2, {0: 0.95})], SPEC)
    spk = [(c.speaker, c.text) for c in lines]
    assert spk[0] == ("SPEAKER_01", "w0 w1 w2 w3")
    assert spk[1] == ("SPEAKER_??", "w4 w5 w6 w7")
    assert spk[2][0] == "SPEAKER_01" and spk[2][1].startswith("w8")


def test_a_labelled_line_never_contains_an_unsure_word():
    rng = np.random.default_rng(3)
    turns = [(i * 0.4, i * 0.4 + 0.4, {int(rng.integers(0, 2)): float(rng.uniform(0.4, 1.0)),
                                       int(rng.integers(0, 2)): float(rng.uniform(0.0, 0.6))}) for i in range(10)]
    for cut in (0.6, 0.7, 0.8, 0.9):
        lines, _ = run(turns, SPEC, sure=cut, t_end=4.2)
        for c in lines:
            if c.speaker != "SPEAKER_??":
                assert all(w.share >= cut and not w.unsure for w in c.words), (cut, c)


def test_a_blip_of_another_speaker_is_not_folded_into_a_label_it_does_not_match():
    # speaker 1 talks; for 0.24 s the diarizer clearly hears speaker 2 (too short to be a new line)
    lines, _ = run([(0, 1.25, {0: 0.95}), (1.25, 1.5, {1: 0.95}), (1.5, 3.2, {0: 0.95})], SPEC)
    for c in lines:
        if c.speaker == "SPEAKER_01":
            assert "w5" not in c.text.split()               # w5 (1.25-1.45 s) is speaker 2's
    assert any(c.speaker == "SPEAKER_??" and c.text == "w5" for c in lines)


def test_scoring_counts_unsure_words_as_unlabelled():
    lines, _ = run([(0, 3.2, {0: 0.6, 1: 0.5})], SPEC)
    fw = M.final_words(lines)
    assert all(w.speaker == "SPEAKER_??" for w in fw)


def test_voice_check_shows_lines_without_a_speaker_until_decided():
    """Engine routing with [fusion] voice_check = on: growing lines go out without a speaker
    (pending), a finished line goes to the check, and only the verdict shows (or withholds) the
    speaker - never a speaker first and then taken away."""
    from types import SimpleNamespace
    from lcf.engine import Engine
    from lcf.events import Relabel, Word
    sent, checked = [], []

    class E:                                              # the engine's routing methods only
        _to_sinks, _gate_relabel, _on_verdict = Engine._to_sinks, Engine._gate_relabel, Engine._on_verdict
        voice_gate = True
        streams = {"app": SimpleNamespace(local=False)}
        speakers = SimpleNamespace(verify=lambda ev, audio=None: checked.append(ev), on_commit=lambda ev: None)
        clock = SimpleNamespace(seconds=lambda: 9.0)
        _gate_shown: dict = {}
        _gate_relabelled: set = set()

        def _emit_sinks(self, ev):
            sent.append(ev)

        def audio_for(self, sid, t0, t1):
            return None
    e = E()
    words = [Word(w="hi", t0=0, t1=0.4, speaker="SPEAKER_01")]
    c = Commit(stream_id="app", seg_id="a", speaker="SPEAKER_01", speaker_conf=0.9, text="hi",
               words=words, t0=0, t1=0.4)
    e._to_sinks(c)                                        # still growing
    assert sent[-1].speaker == "SPEAKER_??" and sent[-1].pending and not checked
    e._to_sinks(c.model_copy(update={"final": True}))     # finished: checked, nothing shown yet
    assert len(sent) == 1 and checked[-1].seg_id == "a"
    e._on_verdict(checked[-1], True, {"checked": True, "ok": True})
    assert sent[-1].speaker == "SPEAKER_01" and sent[-1].voice["ok"]
    e._to_sinks(Relabel(seg_ids=["a"], old_speaker="SPEAKER_01", new_speaker="SPEAKER_02"))
    assert sent[-1].speaker == "SPEAKER_??" and sent[-1].words[0].unsure   # its check was for SPEAKER_01
    b = c.model_copy(update={"seg_id": "b", "final": True})
    e._to_sinks(b)
    e._on_verdict(checked[-1], False, {"checked": True, "ok": False})
    assert sent[-1].seg_id == "b" and sent[-1].speaker == "SPEAKER_??" and sent[-1].words[0].unsure
    c2 = c.model_copy(update={"seg_id": "n", "final": True})
    e._to_sinks(c2)
    e._on_verdict(checked[-1], True, {"checked": True, "new_voice": True, "new_label": "SPEAKER_07"})
    assert sent[-1].speaker == "SPEAKER_07" and sent[-1].words[0].speaker == "SPEAKER_07"
