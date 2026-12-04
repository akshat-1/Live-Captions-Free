"""lcf's own runner for NeMo streaming transducers (lcf/asr/nemo_ort.py): the pieces that must behave
like sherpa-onnx's. Token-for-token checks against sherpa on real audio need the models and are in
docs/results.md (GPU greedy: identical words and timestamps)."""
import numpy as np

from lcf.asr.nemo_ort import BpeEncoder, ContextGraph, NemoSession
from lcf.asr.sherpa_transducer import engine_for
from lcf.config import load_settings


def test_bpe_encoder_best_split_and_ties():
    # scores = -id (as ensure_bpe_vocab writes them): lower id = preferred piece
    pieces = ["<unk>", "▁ab", "▁a", "b", "c", "▁abc", "bc"]
    enc = BpeEncoder(pieces, [-float(i) for i in range(len(pieces))])
    assert [pieces[i] for i in enc.encode("abc")] == ["▁ab", "c"]       # -1-4 = -5 beats -5 (▁abc) on tie -> shorter
    assert [pieces[i] for i in enc.encode("ab")] == ["▁ab"]
    assert enc.encode("x") == [0, 0, 0, 0]                                # unknown bytes -> <unk> each ("▁" is 3 bytes)


def test_context_graph_boosts_a_full_match_and_cancels_a_partial_one():
    g = ContextGraph([[1, 2]], context_score=2.0)
    s1, st = g.forward_one_step(g.root, 1)
    s2, st2 = g.forward_one_step(st, 2)
    assert (s1, s2) == (2.0, 2.0) and st2 is g.root                      # full phrase: +4, back to root
    s1, st = g.forward_one_step(g.root, 1)
    s3, st3 = g.forward_one_step(st, 9)
    assert s1 + s3 == 0.0 and st3 is g.root                               # partial match: boost taken back


def test_context_graph_overlapping_phrases():
    g = ContextGraph([[1, 2, 3], [2, 3]], context_score=1.0)
    total, st = 0.0, g.root
    for t in (1, 2, 3):
        sc, st = g.forward_one_step(st, t)
        total += sc
    assert total == 3.0 and st is g.root


class FakeModel:
    """Decoder output = number of tokens emitted so far. Joiner: one token 5 at each even frame,
    blank otherwise."""
    blank = 9
    max_active_paths = 4
    subsampling = 8
    pred_shape = (1, 1, 2)
    texts = [f" w{i}" for i in range(10)]

    def run_decoder(self, token, states):
        n = float(states[0].reshape(-1)[0]) + (token != self.blank)
        st = np.full(self.pred_shape, n, np.float32)
        return np.array([n], np.float32), [st, st]

    def run_joiner(self, enc_frame, dec_out):
        logit = np.full(10, -5.0)
        f = int(enc_frame[0])
        if f % 2 == 0 and dec_out[0] <= f // 2:
            logit[5] = 5.0
        else:
            logit[self.blank] = 5.0
        return logit


def _session(decoding, k=4):
    m = FakeModel()
    m.decoding = decoding
    m.max_active_paths = k
    s = NemoSession.__new__(NemoSession)
    s.m, s._graph, s._frame_offset, s._hyps = m, None, 0, None
    s.tokens, s.times, s._dec_out = [], [], None
    s._dec_states = [np.zeros(m.pred_shape, np.float32)] * 2
    return s


def test_beam_width_one_equals_greedy_and_beam_finds_the_same_path():
    enc = np.arange(6, dtype=np.float32)[:, None].repeat(4, 1)
    g, b1, b4 = _session("greedy_search"), _session("modified_beam_search", 1), _session("modified_beam_search", 4)
    for chunk in (enc[:3], enc[3:]):                                      # two chunks: state carries over
        g._greedy(chunk); g._frame_offset += len(chunk)
        b1._beam(chunk); b1._frame_offset += len(chunk)
        b4._beam(chunk); b4._frame_offset += len(chunk)
    assert g.tokens == [5, 5, 5] and g.times == [0, 2, 4]
    assert (b1.tokens, b1.times) == (g.tokens, g.times) == (b4.tokens, b4.times)


def test_engine_choice_keeps_sherpa_on_the_cpu():
    s = load_settings(asr={"provider": "cpu"})
    assert engine_for(s, "cpu") == "sherpa"
    s = load_settings(asr={"provider": "cuda", "engine": "sherpa"})
    assert engine_for(s, "cuda") == "sherpa"
    s = load_settings(runtime={"language": "de"}, asr={"provider": "cuda", "engine": "ort"})
    assert engine_for(s, "cuda") == "sherpa"                              # not a NeMo model
