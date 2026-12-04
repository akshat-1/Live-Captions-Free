"""Streaming NeMo cache-aware transducer (Nemotron Speech Streaming) run directly on ONNX Runtime.

Same algorithm as sherpa-onnx's NeMo streaming path (v2.0.3: kaldi-native-fbank features, 25-frame
windows moved by 16 frames, greedy / modified beam search with hotword biasing), checked to give
the same tokens (tests/test_nemo_ort.py, scripts in lcf/bench/profile.py).

Why not just sherpa-onnx: sherpa creates its ONNX Runtime sessions with the default GPU memory
arena, which grows in powers of two. The 1.16 GB FP16 encoder then reserves ~2 GB. Here the
weights are allocated exactly (session.use_device_allocator_for_initializers + kSameAsRequested):
measured 2,144 -> 1,278 MB for the encoder on the RTX 3050 (reports/profile.json). It also lets the
speech model share one ONNX Runtime (and one CUDA context) with the diarizer.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from lcf.asr.sherpa_transducer import find_part, tokens_to_words
from lcf.interfaces import AsrUpdate

log = logging.getLogger(__name__)
SR = 16000
FRAME_SHIFT_S = 0.01
MAX_SYMBOLS_PER_FRAME = 10


# ---- ONNX Runtime sessions --------------------------------------------------------------------
def make_session(path: str | Path, provider: str, num_threads: int = 2, gpu_mem_limit_mb: int = 0):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    providers: list = ["CPUExecutionProvider"]
    if provider == "cuda":
        # weights allocated exactly, not inside a power-of-two arena region
        so.add_session_config_entry("session.use_device_allocator_for_initializers", "1")
        opts = {"arena_extend_strategy": "kSameAsRequested", "cudnn_conv_algo_search": "HEURISTIC"}
        if gpu_mem_limit_mb:
            opts["gpu_mem_limit"] = int(gpu_mem_limit_mb) * 2**20
        providers.insert(0, ("CUDAExecutionProvider", opts))
    elif provider not in ("cpu", "CPUExecutionProvider"):
        providers.insert(0, provider)              # e.g. DmlExecutionProvider, CoreMLExecutionProvider
    return ort.InferenceSession(str(path), so, providers=providers)


# ---- hotwords: sherpa-onnx ContextGraph (Aho-Corasick with boosting) ------------------------------
class ContextState:
    __slots__ = ("token", "token_score", "node_score", "output_score", "is_end", "next", "fail", "output")

    def __init__(self, token: int, token_score: float, node_score: float, output_score: float,
                 is_end: bool = False) -> None:
        self.token, self.token_score, self.node_score = token, token_score, node_score
        self.output_score, self.is_end = output_score, is_end
        self.next: dict[int, ContextState] = {}
        self.fail: ContextState | None = None
        self.output: ContextState | None = None


class ContextGraph:
    def __init__(self, token_ids: list[list[int]], context_score: float, scores: list[float] | None = None):
        self.root = ContextState(-1, 0.0, 0.0, 0.0)
        self.root.fail = self.root
        for i, ids in enumerate(token_ids):
            node = self.root
            score = scores[i] if scores else 0.0
            score = context_score if score == 0.0 else score
            for j, tok in enumerate(ids):
                last = j == len(ids) - 1
                if tok not in node.next:
                    node.next[tok] = ContextState(tok, score, node.node_score + score,
                                                  node.node_score + score if last else 0.0, last)
                else:
                    nx = node.next[tok]
                    nx.token_score = max(score, nx.token_score)
                    nx.node_score = node.node_score + nx.token_score
                    nx.is_end = last or nx.is_end
                    nx.output_score = nx.node_score if nx.is_end else 0.0
                node = node.next[tok]
        self._fill_fail_output()

    def _fill_fail_output(self) -> None:
        from collections import deque
        q = deque()
        for st in self.root.next.values():
            st.fail = self.root
            q.append(st)
        while q:
            cur = q.popleft()
            for tok, st in cur.next.items():
                fail = cur.fail
                if tok in fail.next:
                    fail = fail.next[tok]
                else:
                    fail = fail.fail
                    while tok not in fail.next:
                        fail = fail.fail
                        if fail.token == -1:
                            break
                    if tok in fail.next:
                        fail = fail.next[tok]
                st.fail = fail
                out = fail
                while not out.is_end:
                    out = out.fail
                    if out.token == -1:
                        out = None
                        break
                st.output = out
                st.output_score += 0.0 if out is None else out.output_score
                q.append(st)

    def forward_one_step(self, state: ContextState, token: int) -> tuple[float, ContextState]:
        """Non-strict mode (as sherpa's NeMo beam search calls it)."""
        if token in state.next:
            node = state.next[token]
            score = node.token_score
        else:
            node = state.fail
            while token not in node.next:
                node = node.fail
                if node.token == -1:
                    break
            if token in node.next:
                node = node.next[token]
            score = node.node_score - state.node_score
        if node.output_score != 0:
            out = node.node_score if node.is_end else (node.output.node_score if node.output is not None
                                                       else node.node_score)
            return score + out - node.node_score, self.root
        return score + node.output_score, node


class BpeEncoder:
    """simple-sentencepiece v0.7 (what sherpa-onnx uses for hotwords): best-scoring split of the
    UTF-8 bytes of '▁word' into vocabulary pieces (score = -id, ties -> shorter piece)."""

    def __init__(self, pieces: list[str], scores: list[float]) -> None:
        self.pieces = [p.encode("utf-8") for p in pieces]
        self.scores = scores
        self.by_bytes: dict[bytes, int] = {}
        for i, p in enumerate(self.pieces):
            self.by_bytes.setdefault(p, i)
        self.max_len = max(len(p) for p in self.pieces)
        self.unk = next((i for i, p in enumerate(pieces) if p == "<unk>"), 0)

    def encode(self, text: str) -> list[int]:
        s = "".join("▁" + w for w in text.split()).encode("utf-8")
        n = len(s)
        route: list[tuple[float, int, int]] = [(0.0, 0, 0)] * (n + 1)
        for i in range(n - 1, -1, -1):
            best, best_end, best_idx = -float("inf"), -1, 0
            for L in range(1, min(self.max_len, n - i) + 1):
                idx = self.by_bytes.get(s[i:i + L])
                if idx is None:
                    continue
                sc = self.scores[idx] + route[i + L][0]
                if sc > best or (sc == best and best_end >= i + L):
                    best, best_end, best_idx = sc, i + L, idx
            route[i] = (0.0 if best == -float("inf") else best, best_end, best_idx)
        out, i = [], 0
        while i < n:
            if route[i][1] == -1:
                out.append(self.unk)
                i += 1
            else:
                out.append(route[i][2])
                i = route[i][1]
        return out


# ---- the model ----------------------------------------------------------------------------------
class NemoStreamingORT:
    """StreamingASREngine for NeMo cache-aware streaming transducers on ONNX Runtime."""

    def __init__(self, model_dir: str | Path, file_suffix: str = ".onnx", provider: str = "cuda",
                 num_threads: int = 2, chunk_s: float = 0.16, tail_pad_s: float = 0.48,
                 name: str = "nemo-ort", languages: list[str] | None = None,
                 decoding: str = "greedy_search", hotwords_score: float = 1.5, max_active_paths: int = 4,
                 gpu_mem_limit_mb: int = 0) -> None:
        import onnx
        d = Path(model_dir)
        files = {k: find_part(d, k, file_suffix, provider) for k in ("encoder", "decoder", "joiner")}
        for f in list(files.values()) + [d / "tokens.txt"]:
            if not f.exists():
                raise FileNotFoundError(f"ASR model file missing: {f} (run `lcf-models fetch`)")
        meta = {p.key: p.value for p in onnx.load(str(files["encoder"]), load_external_data=False).metadata_props}
        self.window = int(meta["window_size"])
        self.shift = int(meta["chunk_shift"])
        self.subsampling = int(meta.get("subsampling_factor", 8))
        self.feat_dim = int(meta.get("feat_dim", 128))
        if meta.get("normalize_type", ""):
            raise ValueError(f"feature normalisation {meta['normalize_type']!r} is not supported")
        self.cache_shapes = (
            (1, int(meta["cache_last_channel_dim1"]), int(meta["cache_last_channel_dim2"]),
             int(meta["cache_last_channel_dim3"])),
            (1, int(meta["cache_last_time_dim1"]), int(meta["cache_last_time_dim2"]),
             int(meta["cache_last_time_dim3"])))
        self.pred_shape = (int(meta["pred_rnn_layers"]), 1, int(meta["pred_hidden"]))
        self.enc = make_session(files["encoder"], provider, num_threads, gpu_mem_limit_mb)
        self.dec = make_session(files["decoder"], provider, 1)
        self.joi = make_session(files["joiner"], provider, 1)
        self.provider_in_use = self.enc.get_providers()[0]
        if provider == "cuda" and self.provider_in_use != "CUDAExecutionProvider":
            # ORT silently falls back to the CPU; the FP16 model is unusable there -> let the engine
            # fall back to the CPU (INT8) model instead
            raise RuntimeError("CUDA execution provider not available for the speech model")
        self.enc_in = [i.name for i in self.enc.get_inputs()]
        self.enc_out = [o.name for o in self.enc.get_outputs()]
        self.dec_in = [i.name for i in self.dec.get_inputs()]
        self.dec_out = [o.name for o in self.dec.get_outputs()]
        self.joi_in = [i.name for i in self.joi.get_inputs()]
        toks = []
        for line in (d / "tokens.txt").read_text(encoding="utf-8").splitlines():
            sym, _, idx = line.rpartition(" ")
            toks.append((int(idx), sym))
        self.symbols = [s for _, s in sorted(toks)]
        self.blank = len(self.symbols) - 1
        self.texts = [s.replace("▁", " ") for s in self.symbols]
        self.name = name
        self.languages = languages or ["en"]
        self.chunk_s = chunk_s
        self.tail_pad_s = tail_pad_s
        self.provider = provider
        self.decoding = decoding
        self.hotwords_score = hotwords_score
        self.max_active_paths = max_active_paths
        self._bpe: BpeEncoder | None = None
        if decoding == "modified_beam_search":
            self._bpe = BpeEncoder(self.symbols, [-float(i) for i in range(len(self.symbols))])

    # sherpa-compatible feature options
    @staticmethod
    def fbank_options(feat_dim: int):
        import kaldi_native_fbank as knf
        o = knf.FbankOptions()
        o.frame_opts.dither = 0.0
        o.frame_opts.snip_edges = False
        o.frame_opts.samp_freq = SR
        o.frame_opts.frame_shift_ms = 10.0
        o.frame_opts.frame_length_ms = 25.0
        o.frame_opts.remove_dc_offset = False
        o.frame_opts.preemph_coeff = 0.97
        o.frame_opts.window_type = "hann"
        o.frame_opts.round_to_power_of_two = True
        o.mel_opts.num_bins = feat_dim
        o.mel_opts.low_freq = 0.0
        o.mel_opts.high_freq = 8000.0
        o.mel_opts.is_librosa = True
        return o

    @property
    def supports_hotwords(self) -> bool:
        return self.decoding == "modified_beam_search"

    def context_graph(self, hotwords: list[str] | str | None) -> ContextGraph | None:
        if not hotwords or self._bpe is None:
            return None
        lines = hotwords.split("/") if isinstance(hotwords, str) else list(hotwords)
        ids = []
        for line in lines:
            words = [w for w in line.split() if not w.startswith(":")]
            seq: list[int] = []
            for w in words:
                seq += self._bpe.encode(w)
            if seq:
                ids.append(seq)
        return ContextGraph(ids, self.hotwords_score) if ids else None

    def new_session(self, t_start: float, hotwords: list[str] | None = None) -> "NemoSession":
        hw = None
        if hotwords and self.supports_hotwords:
            from lcf.asr.vocabulary import hotwords as to_string
            hw = to_string(hotwords)
        return NemoSession(self, t_start, self.context_graph(hw))

    # one encoder window -> encoder frames [T, D]
    def run_encoder(self, feats: np.ndarray, states: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
        x = np.ascontiguousarray(feats.T[None, :, :], dtype=np.float32)          # [1, 128, 25]
        length = np.array([self.window], dtype=np.int64)
        out = self.enc.run(self.enc_out, dict(zip(self.enc_in, [x, length, *states])))
        enc = out[0][0].T                                                         # [T, 1024]
        return np.ascontiguousarray(enc), [out[2], out[3], out[4]]

    def run_decoder(self, token: int, states: list[np.ndarray]) -> tuple[np.ndarray, list[np.ndarray]]:
        out = self.dec.run(self.dec_out, {self.dec_in[0]: np.array([[token]], dtype=np.int32),
                                          self.dec_in[1]: np.array([1], dtype=np.int32),
                                          self.dec_in[2]: states[0], self.dec_in[3]: states[1]})
        return out[0], [out[2], out[3]]

    def run_joiner(self, enc_frame: np.ndarray, dec_out: np.ndarray) -> np.ndarray:
        logit = self.joi.run(None, {self.joi_in[0]: enc_frame.reshape(1, -1, 1), self.joi_in[1]: dec_out})[0]
        return logit.reshape(-1).astype(np.float64)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))


class _Hyp:
    __slots__ = ("ys", "ts", "log_prob", "ctx", "dec_out", "dec_states", "frame", "nsym")

    def __init__(self, ys, ts, log_prob, ctx, dec_out, dec_states, frame=0, nsym=0):
        self.ys, self.ts, self.log_prob, self.ctx = ys, ts, log_prob, ctx
        self.dec_out, self.dec_states, self.frame, self.nsym = dec_out, dec_states, frame, nsym


class NemoSession:
    def __init__(self, m: NemoStreamingORT, t_start: float, graph: ContextGraph | None = None) -> None:
        import kaldi_native_fbank as knf
        self.m = m
        self.t_start = t_start
        self._fb = knf.OnlineFbank(m.fbank_options(m.feat_dim))
        self._n = 0
        self._processed = 0                 # feature frames consumed (start of the next window)
        self._states = [np.zeros(m.cache_shapes[0], np.float32), np.zeros(m.cache_shapes[1], np.float32),
                        np.zeros((1,), np.int64)]
        self._frame_offset = 0
        self._graph = graph
        zero = [np.zeros(m.pred_shape, np.float32), np.zeros(m.pred_shape, np.float32)]
        # greedy state
        self.tokens: list[int] = []
        self.times: list[int] = []
        self._dec_out: np.ndarray | None = None
        self._dec_states = zero
        # beam state
        self._hyps: list[_Hyp] | None = None
        self._last_key: tuple[int, int] = (-1, -1)
        self._finished = False

    @property
    def duration_s(self) -> float:
        return self._n / SR

    def accept(self, samples: np.ndarray) -> None:
        if samples.size:
            self._fb.accept_waveform(SR, samples.astype(np.float32, copy=False))
            self._n += samples.shape[0]

    def _ready(self) -> bool:
        return self._processed + self.m.window < self._fb.num_frames_ready

    def _run_ready(self) -> bool:
        ran = False
        while self._ready():
            m = self.m
            feats = np.stack([self._fb.get_frame(self._processed + i) for i in range(m.window)])
            self._processed += m.shift
            self._fb.pop(m.shift)          # knf indexes frames absolutely; drop the ones no window needs
            enc, self._states = m.run_encoder(feats, self._states)
            if m.decoding == "modified_beam_search":
                self._beam(enc)
            else:
                self._greedy(enc)
            self._frame_offset += enc.shape[0]
            ran = True
        return ran

    # sherpa OnlineTransducerGreedySearchNeMoDecoder
    def _greedy(self, enc: np.ndarray) -> None:
        m = self.m
        if self._dec_out is None:
            last = self.tokens[-1] if self.tokens else m.blank
            self._dec_out, self._dec_states = m.run_decoder(last, self._dec_states)
        for t in range(enc.shape[0]):
            for _ in range(MAX_SYMBOLS_PER_FRAME):
                y = int(np.argmax(m.run_joiner(enc[t], self._dec_out)))
                if y == m.blank:
                    break
                self.tokens.append(y)
                self.times.append(t + self._frame_offset)
                self._dec_out, self._dec_states = m.run_decoder(y, self._dec_states)

    # sherpa OnlineTransducerModifiedBeamSearchNeMoDecoder
    def _beam(self, enc: np.ndarray) -> None:
        m = self.m
        T = enc.shape[0]
        K = m.max_active_paths
        if self._hyps is None:
            self._hyps = [_Hyp([], [], 0.0, self._graph.root if self._graph else None, None,
                               [np.zeros(m.pred_shape, np.float32), np.zeros(m.pred_shape, np.float32)])]
        cur = self._hyps
        for h in cur:
            h.frame, h.nsym = 0, 0
        while True:
            min_frame = min(h.frame for h in cur)
            if min_frame >= T:
                break
            cands: list[_Hyp] = []
            for c in cur:
                if c.frame > min_frame:
                    cands.append(c)
                    continue
                if c.nsym >= MAX_SYMBOLS_PER_FRAME:
                    c.frame += 1
                    c.nsym = 0
                    cands.append(c)
                    continue
                if c.dec_out is None:
                    last = c.ys[-1] if c.ys else m.blank
                    c.dec_out, c.dec_states = m.run_decoder(last, c.dec_states)
                lp = _log_softmax(m.run_joiner(enc[c.frame], c.dec_out).astype(np.float32)).astype(np.float32)
                boosted = lp.copy()
                if self._graph is not None and c.ctx is not None:
                    for tok, st in c.ctx.next.items():
                        if 0 <= tok < lp.shape[0]:
                            boosted[tok] += st.token_score
                top = _topk(boosted, K)
                for tok in top:
                    tok = int(tok)
                    if tok == m.blank:
                        cands.append(_Hyp(c.ys, c.ts, c.log_prob + float(lp[tok]), c.ctx, c.dec_out,
                                          c.dec_states, c.frame + 1, 0))
                    else:
                        nh = _Hyp(c.ys + [tok], c.ts + [c.frame + self._frame_offset],
                                  c.log_prob + float(lp[tok]), c.ctx, None, c.dec_states, c.frame, c.nsym + 1)
                        if self._graph is not None:
                            sc, st = self._graph.forward_one_step(nh.ctx, tok)
                            nh.log_prob += sc
                            nh.ctx = st
                        cands.append(nh)
            merged: dict[tuple, _Hyp] = {}
            order: list[tuple] = []
            for h in cands:
                key = (tuple(h.ys), h.frame, h.nsym)
                if key not in merged:
                    merged[key] = h
                    order.append(key)
                elif h.log_prob > merged[key].log_prob:
                    merged[key] = h
            allc = [merged[k] for k in order]
            allc.sort(key=lambda h: -h.log_prob)          # stable, like partial_sort's leading order
            cur = allc[:K]
        self._hyps = cur
        best = max(cur, key=lambda h: h.log_prob)
        self.tokens, self.times = best.ys, best.ts

    def _words(self):
        m = self.m
        step = FRAME_SHIFT_S * m.subsampling
        return tokens_to_words([m.texts[t] for t in self.tokens], [t * step for t in self.times],
                               self.t_start, self._n / SR)

    def decode(self) -> AsrUpdate | None:
        if not self._run_ready():
            return None
        words = self._words()
        key = (len(words), sum(len(w.w) for w in words))
        if key == self._last_key:
            return None
        self._last_key = key
        return AsrUpdate(words=words, n_stable=max(0, len(words) - 1))

    def finish(self) -> AsrUpdate:
        if not self._finished:
            self._finished = True
            pad = int(SR * self.m.tail_pad_s)
            if pad:
                self.accept(np.zeros(pad, dtype=np.float32))
                self._n -= pad
            self._fb.input_finished()
            self._run_ready()
        words = self._words()
        return AsrUpdate(words=words, n_stable=len(words), final=True)


def _topk(x: np.ndarray, k: int) -> np.ndarray:
    idx = np.argpartition(-x, k)[:k]
    return idx[np.argsort(-x[idx], kind="stable")]
