"""Streaming speaker diarization with NVIDIA Sortformer v2.x (4 speakers) through ONNX Runtime.

The ONNX graph is one "step": (new chunk features, speaker cache, FIFO) -> speaker probabilities
for cache+FIFO+chunk frames and embeddings for the new chunk. The streaming *state* management lives
here, ported from NeMo's ``SortformerModules.streaming_update`` (via the parakeet-rs reference):

* a FIFO of the most recent frame embeddings,
* a speaker cache that keeps the *most informative* frames per speaker (not just the latest), which
  is what keeps speaker IDs consistent over a long session ("arrival order" IDs).

Features follow NeMo's AudioToMelSpectrogramPreprocessor for this model: 128 mels, n_fft 512,
25 ms symmetric Hann window, 10 ms hop, pre-emphasis 0.97, log(x + 2^-24), no normalisation.
They are computed incrementally with the true left context, so chunk boundaries add no artefacts.
"""
from __future__ import annotations

import logging
import math

import numpy as np

from lcf.interfaces import DiarFrames

log = logging.getLogger(__name__)

SR = 16000
N_FFT, WIN, HOP, N_MELS = 512, 400, 160, 128
PREEMPH = 0.97
LOG_GUARD = 2.0 ** -24
SUBSAMPLING = 8                       # 8 mel frames (10 ms) -> 1 model frame (80 ms)
FRAME_S = 0.08
EMB_DIM = 512

# cache-compression constants (NeMo defaults for v2.x)
SIL_FRAMES_PER_SPK = 3
PRED_SCORE_THRESHOLD = 0.25
STRONG_BOOST_RATE = 0.75
WEAK_BOOST_RATE = 1.5
MIN_POS_SCORES_RATE = 0.5
SIL_THRESHOLD = 0.2


# ---------------------------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------------------------
def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, math.log(6.4) / 27.0
    f = np.asarray(f, dtype=np.float64)
    return np.where(f < min_log_hz, f / f_sp, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) / logstep)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    f_sp, min_log_hz = 200.0 / 3, 1000.0
    min_log_mel, logstep = min_log_hz / f_sp, math.log(6.4) / 27.0
    m = np.asarray(m, dtype=np.float64)
    return np.where(m < min_log_mel, m * f_sp, min_log_hz * np.exp(logstep * (m - min_log_mel)))


def mel_filterbank(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    """librosa.filters.mel(sr, n_fft, n_mels, fmin=0, fmax=sr/2, htk=False, norm='slaney')."""
    fft_freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    mel_pts = _mel_to_hz(np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2), n_mels + 2))
    fdiff = np.diff(mel_pts)
    ramps = mel_pts[:, None] - fft_freqs[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = np.maximum(0, np.minimum(lower, upper))
    weights *= (2.0 / (mel_pts[2:n_mels + 2] - mel_pts[:n_mels]))[:, None]
    return weights.astype(np.float32)


class MelFrontend:
    """Incremental NeMo-style log-mel features. Frame k is centred on sample k*HOP (zero padding
    only before the very first sample, exactly like torch.stft(center=True) on the whole stream)."""

    def __init__(self) -> None:
        n = np.arange(WIN)
        hann = 0.5 - 0.5 * np.cos(2 * np.pi * n / (WIN - 1))          # periodic=False
        self.window = np.zeros(N_FFT, dtype=np.float32)
        off = (N_FFT - WIN) // 2
        self.window[off:off + WIN] = hann
        self.mel = mel_filterbank()
        self.reset()

    def reset(self) -> None:
        self._buf = np.zeros(N_FFT // 2, dtype=np.float32)   # centre padding (left zeros)
        self._buf_start = -(N_FFT // 2)                       # stream index of _buf[0]
        self._prev = 0.0                                      # last raw sample (pre-emphasis)
        self._first = True
        self.frames_done = 0

    def push(self, x: np.ndarray) -> np.ndarray:
        """Add raw samples; returns the newly completed frames [k, 128]."""
        x = np.asarray(x, dtype=np.float32)
        if x.size:
            y = np.empty_like(x)
            if self._first:
                y[0] = x[0]
                self._first = False
            else:
                y[0] = x[0] - PREEMPH * self._prev
            y[1:] = x[1:] - PREEMPH * x[:-1]
            self._prev = float(x[-1])
            self._buf = np.concatenate([self._buf, y])
        stream_end = self._buf_start + self._buf.shape[0]
        # frame k needs stream samples [k*HOP - 256, k*HOP + 256)
        n_ready = max(0, (stream_end - N_FFT // 2) // HOP + 1 - self.frames_done)
        if n_ready == 0:
            return np.zeros((0, N_MELS), dtype=np.float32)
        ks = self.frames_done + np.arange(n_ready)
        starts = ks * HOP - N_FFT // 2 - self._buf_start
        idx = starts[:, None] + np.arange(N_FFT)[None, :]
        frames = self._buf[idx] * self.window[None, :]
        spec = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        feats = np.log(spec.astype(np.float32) @ self.mel.T + LOG_GUARD).astype(np.float32)
        self.frames_done += n_ready
        # keep only what the next frame needs
        keep_from = self.frames_done * HOP - N_FFT // 2 - self._buf_start
        if keep_from > 0:
            self._buf = self._buf[keep_from:]
            self._buf_start += keep_from
        return feats

    def flush(self) -> np.ndarray:
        """End of stream: zero-pad the right edge like center=True and emit the remaining frames."""
        return self.push(np.zeros(N_FFT // 2, dtype=np.float32))


# ---------------------------------------------------------------------------------------------
# Streaming state machine
# ---------------------------------------------------------------------------------------------
class StreamingSortformer:
    """StreamingDiarizer. ``feed`` raw 16 kHz audio; get back per-80ms-frame speaker probabilities."""

    frame_s = FRAME_S

    def __init__(self, model_path: str, provider: str = "cuda", chunk_len: int = 6,
                 right_context: int = 7, fifo_len: int = 188, spkcache_len: int = 188,
                 spkcache_update_period: int = 144, gpu_mem_limit_mb: int = 1024,
                 num_threads: int = 2, allow_spinning: bool | None = None) -> None:
        self.model_path, self.gpu_mem_limit_mb, self.num_threads = model_path, gpu_mem_limit_mb, num_threads
        self.sess, self._run_opts, self.provider_in_use, self.allow_spinning = \
            self.new_session(provider, num_threads, allow_spinning)
        self._next: tuple | None = None          # a session to switch to before the next step
        self.switches: list[tuple] = []          # (step index, provider, spinning) of each switch
        outs = {o.name for o in self.sess.get_outputs()}
        if "spkcache_fifo_chunk_preds" not in outs:
            raise ValueError("expected a Sortformer v2.x streaming export (spkcache_fifo_chunk_preds)")
        self.n_spk = int(self.sess.get_outputs()[0].shape[-1] or 4)
        self.max_speakers = self.n_spk
        self.chunk_len, self.right_context = chunk_len, right_context
        self.fifo_len, self.spkcache_len = fifo_len, spkcache_len
        self.update_period = spkcache_update_period
        if spkcache_len % self.n_spk:
            raise ValueError("spkcache_len must be a multiple of the speaker count")
        self.frame_s = FRAME_S
        self.latency_s = (chunk_len + right_context) * FRAME_S
        self.mel = MelFrontend()
        self.step_ms: list[float] = []
        self.reset()

    def new_session(self, provider: str, num_threads: int | None = None,
                    allow_spinning: bool | None = None) -> tuple:
        """Build an ONNX Runtime session for this model: (session, run options, provider in use,
        spinning). The streaming state (speaker cache, FIFO, features) lives in this object, not in
        the session, so a session can be swapped mid-stream with `install` (power source changed,
        or speaker labels moved to the GPU) without losing who is who. Thread affinity: ONNX
        Runtime's workers copy the mask of the thread calling this."""
        import onnxruntime as ort

        num_threads = self.num_threads if num_threads is None else num_threads
        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = num_threads
        if allow_spinning is not None:          # None = ONNX Runtime's default (spinning on)
            so.add_session_config_entry("session.intra_op.allow_spinning", "1" if allow_spinning else "0")
        providers: list = ["CPUExecutionProvider"]
        from lcf import cuda_libs
        if provider.startswith("openvino"):     # experiment (G2b): "openvino:CPU" | "openvino:GPU"
            dev = provider.split(":", 1)[1] if ":" in provider else "CPU"
            providers.insert(0, ("OpenVINOExecutionProvider", {"device_type": dev}))
        if provider == "cuda" and not cuda_libs.claim_cuda("ort"):
            log.warning("diarizer on the CPU: sherpa-onnx already uses CUDA in this process")
            provider = "cpu"
        if provider == "cuda":
            so.add_session_config_entry("session.use_device_allocator_for_initializers", "1")
            providers.insert(0, ("CUDAExecutionProvider", {
                "arena_extend_strategy": "kSameAsRequested",
                "gpu_mem_limit": int(self.gpu_mem_limit_mb) * 1024 * 1024,
                "cudnn_conv_algo_search": "HEURISTIC",
            }))
        sess = ort.InferenceSession(self.model_path, so, providers=providers)
        in_use = sess.get_providers()[0]
        # The FIFO / speaker cache grow step by step, so every run has new tensor shapes and the CUDA
        # arena keeps all the odd-sized blocks: the larger cache setting grew to 3.25 GB this way.
        # Releasing the arena after each run keeps it small at no measurable speed cost
        # (measured 2026-12-01: same 114 ms/step; fits a 768 MB cap instead of > 2 GB).
        run_opts = ort.RunOptions()
        if in_use == "CUDAExecutionProvider":
            run_opts.add_run_config_entry("memory.enable_memory_arena_shrinkage", "gpu:0")
        return sess, run_opts, in_use, allow_spinning

    def install(self, bundle: tuple) -> None:
        """Use this session (from new_session) from the next step on; thread-safe."""
        self._next = bundle

    # ---- public --------------------------------------------------------------------------------
    def reset(self) -> None:
        self.mel.reset()
        self._feats = np.zeros((0, N_MELS), dtype=np.float32)
        self._feat_start = 0                         # mel frame index of _feats[0]
        self._next_model_frame = 0                   # next 80 ms frame to emit
        self.spkcache = np.zeros((0, EMB_DIM), np.float32)
        self.spkcache_preds: np.ndarray | None = None
        self.fifo = np.zeros((0, EMB_DIM), np.float32)
        self.fifo_preds = np.zeros((0, self.n_spk), np.float32)
        self.mean_sil_emb = np.zeros(EMB_DIM, np.float32)
        self.n_sil_frames = 0

    def feed(self, samples: np.ndarray, start_time: float = 0.0) -> list[DiarFrames]:
        """Returns frames whose t0 is in *stream seconds* (sample_index / 16000)."""
        new = self.mel.push(samples)
        if new.shape[0]:
            self._feats = np.concatenate([self._feats, new])
        return self._run_ready(final=False)

    def flush(self) -> list[DiarFrames]:
        new = self.mel.flush()
        if new.shape[0]:
            self._feats = np.concatenate([self._feats, new])
        return self._run_ready(final=True)

    # ---- internals ----------------------------------------------------------------------------
    def _run_ready(self, final: bool) -> list[DiarFrames]:
        out: list[DiarFrames] = []
        feed = (self.chunk_len + self.right_context) * SUBSAMPLING   # mel frames per step
        while True:
            start = self._next_model_frame * SUBSAMPLING - self._feat_start
            avail = self._feats.shape[0] - start
            if avail <= 0 or (avail < feed and not final):
                break
            cur = min(feed, avail)
            chunk = self._feats[start:start + cur]
            if cur < feed:
                chunk = np.concatenate([chunk, np.zeros((feed - cur, N_MELS), np.float32)])
            preds = self._step(chunk[None], cur)
            n = preds.shape[0]
            out.append(DiarFrames(t0=self._next_model_frame * FRAME_S, frame_s=FRAME_S,
                                  probs=preds, start_sample=self._next_model_frame * SUBSAMPLING * HOP))
            self._next_model_frame += n
            drop = self._next_model_frame * SUBSAMPLING - self._feat_start   # features now unused
            if drop > 0:
                self._feats = self._feats[drop:]
                self._feat_start += drop
            if n == 0 or (final and cur < feed):
                break
        return out

    def _step(self, chunk_feat: np.ndarray, current_len: int) -> np.ndarray:
        import time
        nxt, self._next = self._next, None
        if nxt is not None:                  # between two steps: the state carries over
            self.sess, self._run_opts, self.provider_in_use, self.allow_spinning = nxt
            self.switches.append((len(self.step_ms), self.provider_in_use, self.allow_spinning))
        spk_n, fifo_n = self.spkcache.shape[0], self.fifo.shape[0]
        t = time.perf_counter()
        preds_all, embs, _ = self.sess.run(None, {
            "chunk": chunk_feat.astype(np.float32),
            "chunk_lengths": np.array([current_len], np.int64),
            "spkcache": self.spkcache[None],
            "spkcache_lengths": np.array([spk_n], np.int64),
            "fifo": self.fifo[None],
            "fifo_lengths": np.array([fifo_n], np.int64),
        }, self._run_opts)
        self.step_ms.append((time.perf_counter() - t) * 1000)
        if len(self.step_ms) > 20000:      # bounded; a 2 h session fits (reports use all)
            self.step_ms = self.step_ms[-10000:]
        preds_all, embs = preds_all[0], embs[0]
        valid = math.ceil(current_len / SUBSAMPLING)
        keep = min(self.chunk_len, valid)
        fifo_preds = preds_all[spk_n:spk_n + fifo_n]
        chunk_preds = preds_all[spk_n + fifo_n:spk_n + fifo_n + keep]
        chunk_embs = embs[:keep]

        self.fifo = np.concatenate([self.fifo, chunk_embs])
        self.fifo_preds = np.concatenate([fifo_preds, chunk_preds])

        if self.fifo.shape[0] > self.fifo_len:
            pop = max(self.update_period, keep - self.fifo_len + fifo_n)
            pop = min(pop, self.fifo.shape[0])
            pop_embs, pop_preds = self.fifo[:pop], self.fifo_preds[:pop]
            self._update_silence_profile(pop_embs, pop_preds)
            self.fifo, self.fifo_preds = self.fifo[pop:], self.fifo_preds[pop:]
            self.spkcache = np.concatenate([self.spkcache, pop_embs])
            if self.spkcache_preds is not None:
                self.spkcache_preds = np.concatenate([self.spkcache_preds, pop_preds])
            if self.spkcache.shape[0] > self.spkcache_len:
                if self.spkcache_preds is None:
                    self.spkcache_preds = np.concatenate([preds_all[:spk_n], pop_preds])
                self._compress_spkcache()
        return chunk_preds.astype(np.float32)

    def _update_silence_profile(self, embs: np.ndarray, preds: np.ndarray) -> None:
        sil = preds.sum(axis=1) < SIL_THRESHOLD
        k = int(sil.sum())
        if k:
            total = self.mean_sil_emb * self.n_sil_frames + embs[sil].sum(axis=0)
            self.n_sil_frames += k
            self.mean_sil_emb = (total / self.n_sil_frames).astype(np.float32)

    def _compress_spkcache(self) -> None:
        preds = self.spkcache_preds
        assert preds is not None
        n_frames = self.spkcache.shape[0]
        per_spk = self.spkcache_len // self.n_spk - SIL_FRAMES_PER_SPK
        if per_spk <= 0:
            self.spkcache = self.spkcache[:self.spkcache_len]
            self.spkcache_preds = preds[:self.spkcache_len]
            return
        strong = int(per_spk * STRONG_BOOST_RATE)
        weak = int(per_spk * WEAK_BOOST_RATE)
        min_pos = int(per_spk * MIN_POS_SCORES_RATE)

        scores = self._log_pred_scores(preds)
        scores = self._disable_low_scores(preds, scores, min_pos)
        scores = self._boost_topk(scores, strong, 2.0)
        scores = self._boost_topk(scores, weak, 1.0)
        if SIL_FRAMES_PER_SPK > 0:
            scores = np.concatenate([scores, np.full((SIL_FRAMES_PER_SPK, self.n_spk), np.inf,
                                                     np.float32)])
        idx, disabled = self._topk_indices(scores, n_frames)
        new_embs = np.where(disabled[:, None], self.mean_sil_emb[None, :], self.spkcache[idx])
        new_preds = np.where(disabled[:, None], 0.0, preds[idx]).astype(np.float32)
        self.spkcache = new_embs.astype(np.float32)
        self.spkcache_preds = new_preds

    @staticmethod
    def _log_pred_scores(preds: np.ndarray) -> np.ndarray:
        p = np.maximum(preds, PRED_SCORE_THRESHOLD)
        log_p = np.log(p)
        log_1p = np.log(np.maximum(1.0 - p, PRED_SCORE_THRESHOLD))
        return (log_p - log_1p + log_1p.sum(axis=1, keepdims=True) - math.log(0.5)).astype(np.float32)

    @staticmethod
    def _disable_low_scores(preds: np.ndarray, scores: np.ndarray, min_pos: int) -> np.ndarray:
        scores = scores.copy()
        is_speech = preds > 0.5
        scores[~is_speech] = -np.inf
        is_pos = scores > 0
        enough_pos = is_pos.sum(axis=0) >= min_pos           # per speaker
        scores[(~is_pos) & is_speech & enough_pos[None, :]] = -np.inf
        return scores

    @staticmethod
    def _boost_topk(scores: np.ndarray, k: int, scale: float) -> np.ndarray:
        scores = scores.copy()
        k = min(k, scores.shape[0])
        if k <= 0:
            return scores
        top = np.argpartition(-scores, k - 1, axis=0)[:k]     # [k, S] best frames per speaker
        # -inf (disabled) entries stay -inf after the boost, exactly like NeMo
        np.subtract.at(scores, (top, np.arange(scores.shape[1])[None, :]), scale * math.log(0.5))
        return scores

    def _topk_indices(self, scores: np.ndarray, n_frames_no_sil: int) -> tuple[np.ndarray, np.ndarray]:
        n_frames = scores.shape[0]
        flat = scores.T.reshape(-1)                            # speaker-major (S*T)
        k = self.spkcache_len
        order = np.argsort(-flat, kind="stable")[:k]
        vals = flat[order]
        order = np.where(np.isneginf(vals), np.iinfo(np.int64).max, order)
        order = np.sort(order)
        disabled = order == np.iinfo(np.int64).max
        frame = np.where(disabled, 0, order % n_frames)
        disabled |= frame >= n_frames_no_sil
        frame = np.where(disabled, 0, frame)
        return frame.astype(np.int64), disabled


def build_from_settings(settings, ac: bool | None = None) -> StreamingSortformer:
    d = settings.diar
    path = settings.runtime.models_path / settings.models["diar"]["sortformer"]["file"]
    if not path.exists():
        raise FileNotFoundError(f"diarization model missing: {path} (run `lcf-models fetch`)")
    return StreamingSortformer(str(path), provider=d.provider, chunk_len=d.chunk_len,
                               right_context=d.right_context, fifo_len=d.fifo_len,
                               spkcache_len=d.spkcache_len,
                               spkcache_update_period=d.spkcache_update_period,
                               num_threads=d.num_threads, allow_spinning=spinning(d, ac))


def spinning(d, ac: bool | None = None) -> bool | None:
    """[diar] allow_spinning -> session option. auto: on the CPU, spinning when on mains power (or
    unknown) and off on battery (`ac` False; G2b round 2); a GPU keeps the runtime's default."""
    v = str(getattr(d, "allow_spinning", "auto")).lower()
    if v in ("on", "true", "1"):
        return True
    if v in ("off", "false", "0"):
        return False
    if d.provider != "cpu":
        return None
    return ac is not False
