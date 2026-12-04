"""Streaming speech-to-text through sherpa-onnx (cache-aware NeMo transducers such as Nemotron
Speech Streaming). The model keeps its own left context between chunks, so audio is never sliced
mid-word and emitted tokens never change afterwards (greedy decoding).

Word building: sherpa returns sub-word tokens with start times; a token starting with a space
begins a new word. Every word except the last is stable (it can't grow any more); the last word
becomes stable when the next word starts or the utterance finishes.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from lcf.interfaces import AsrUpdate, AsrWord

log = logging.getLogger(__name__)
SR = 16000
LAST_WORD_TAIL_S = 0.24        # estimated duration after the last token's start time
MAX_WORD_S = 1.2


def tokens_to_words(tokens: list[str], times: list[float], t_offset: float,
                    audio_end_s: float) -> list[AsrWord]:
    """Group sub-word tokens into words with [t0, t1] (session seconds)."""
    groups: list[tuple[str, float, float]] = []      # text, first token time, last token time
    for tok, ts in zip(tokens, times):
        if not tok:
            continue
        starts_word = tok.startswith(" ") or not groups
        if starts_word:
            groups.append((tok.strip(), ts, ts))
        else:
            text, t0, _ = groups[-1]
            groups[-1] = (text + tok, t0, ts)
    words: list[AsrWord] = []
    for i, (text, t0, tl) in enumerate(groups):
        if not text:
            continue
        if i + 1 < len(groups):
            t1 = min(groups[i + 1][1], tl + MAX_WORD_S)
        else:
            t1 = min(max(tl + LAST_WORD_TAIL_S, t0 + 0.05), audio_end_s)
        t1 = max(t1, t0 + 0.02)
        words.append(AsrWord(text, t_offset + t0, t_offset + t1))
    return words


class SherpaSession:
    def __init__(self, engine: "SherpaTransducerASR", t_start: float, hotwords: str | None = None) -> None:
        self._eng = engine
        self._rec = engine.recognizer
        self._stream = self._rec.create_stream(hotwords) if hotwords else self._rec.create_stream()
        self.t_start = t_start
        self._n = 0
        self._last_key: tuple[int, int] = (-1, -1)
        self._finished = False

    @property
    def duration_s(self) -> float:
        return self._n / SR

    def accept(self, samples: np.ndarray) -> None:
        if samples.size:
            self._stream.accept_waveform(SR, samples.astype(np.float32, copy=False))
            self._n += samples.shape[0]

    def _words(self) -> list[AsrWord]:
        r = self._rec.get_result_all(self._stream)
        return tokens_to_words(list(r.tokens), list(r.timestamps), self.t_start,
                               self._n / SR)

    def decode(self) -> AsrUpdate | None:
        """Run any ready chunks; returns an update only when the text changed."""
        ran = False
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
            ran = True
        if not ran:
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
            pad = int(SR * self._eng.tail_pad_s)
            if pad:
                self._stream.accept_waveform(SR, np.zeros(pad, dtype=np.float32))
            self._stream.input_finished()
            while self._rec.is_ready(self._stream):
                self._rec.decode_stream(self._stream)
        words = self._words()
        return AsrUpdate(words=words, n_stable=len(words), final=True)


def find_part(d: Path, part: str, suffix: str = ".onnx", provider: str = "cpu") -> Path:
    """encoder / decoder / joiner file in a model folder. Exports name them differently
    ("encoder.onnx", "encoder-epoch-99-avg-1.int8.onnx", ...): exact name first, then any file of
    that part, preferring int8 on the CPU (faster) and full precision on the GPU."""
    exact = d / f"{part}{suffix}"
    if exact.exists():
        return exact
    cands = sorted(p for p in d.glob(f"{part}*.onnx"))
    if not cands:
        return exact                       # reported as missing by the caller
    int8 = [p for p in cands if ".int8." in p.name]
    full = [p for p in cands if ".int8." not in p.name]
    order = (int8 + full) if provider == "cpu" else (full + int8)
    return order[0]


class SherpaTransducerASR:
    """StreamingASREngine backed by sherpa-onnx OnlineRecognizer.from_transducer."""

    def __init__(self, model_dir: str | Path, file_suffix: str = ".onnx", provider: str = "cuda",
                 num_threads: int = 2, chunk_s: float = 0.16, tail_pad_s: float = 0.48,
                 model_type: str = "nemo_transducer", name: str = "sherpa-transducer",
                 languages: list[str] | None = None, decoding: str = "greedy_search",
                 hotwords_score: float = 1.5) -> None:
        import sherpa_onnx as so  # imported late so CUDA libs can be preloaded first

        d = Path(model_dir)
        files = {k: find_part(d, k, file_suffix, provider) for k in ("encoder", "decoder", "joiner")}
        for f in list(files.values()) + [d / "tokens.txt"]:
            if not f.exists():
                raise FileNotFoundError(f"ASR model file missing: {f} (run `lcf-models fetch`)")
        self.name = name
        self.languages = languages or ["en"]
        self.chunk_s = chunk_s
        self.tail_pad_s = tail_pad_s
        self.provider = provider
        self.decoding = decoding
        extra = {}
        if decoding == "modified_beam_search":          # needed for custom vocabulary (hotwords)
            from lcf.asr.vocabulary import ensure_bpe_vocab
            extra = dict(modeling_unit="bpe", bpe_vocab=str(ensure_bpe_vocab(d)), hotwords_score=hotwords_score)
        self.recognizer = so.OnlineRecognizer.from_transducer(
            encoder=str(files["encoder"]), decoder=str(files["decoder"]), joiner=str(files["joiner"]),
            tokens=str(d / "tokens.txt"), num_threads=num_threads, sample_rate=SR,
            provider=provider, model_type=model_type, decoding_method=decoding,
            enable_endpoint_detection=False, **extra,
        )

    @property
    def supports_hotwords(self) -> bool:
        return self.decoding == "modified_beam_search"

    def new_session(self, t_start: float, hotwords: list[str] | None = None) -> SherpaSession:
        hw = None
        if hotwords and self.supports_hotwords:
            from lcf.asr.vocabulary import hotwords as to_string
            hw = to_string(hotwords)
        return SherpaSession(self, t_start, hw)


def engine_for(settings, provider: str | None = None) -> str:
    """"ort" (lcf/asr/nemo_ort.py) or "sherpa" for the current language and device. auto = ort for
    NeMo streaming models on the GPU (exact GPU memory); sherpa-onnx everywhere else (the CPU path
    is unchanged: same INT8 model, same runtime as the published WER)."""
    want = getattr(settings.asr, "engine", "auto")
    provider = provider or settings.asr.provider
    nemo = settings.asr_model_entry().get("model_type", "") == "nemo_transducer"
    if want == "sherpa" or not nemo or (want == "auto" and provider != "cuda"):
        return "sherpa"
    try:
        import kaldi_native_fbank  # noqa: F401
        import onnxruntime as ort
        cuda_ok = "CUDAExecutionProvider" in ort.get_available_providers()
    except ImportError:
        if want == "ort":
            raise
        return "sherpa"
    if want == "auto" and not cuda_ok:
        return "sherpa"
    return "ort"


def build_from_settings(settings):
    from lcf import cuda_libs
    entry = settings.asr_model_entry()
    prov = settings.asr.provider
    engine = engine_for(settings, prov)
    if prov == "cuda" and not cuda_libs.claim_cuda(engine):
        # the other ONNX Runtime build already uses CUDA in this process (two crash it): e.g. the
        # English model on the GPU and now a sherpa-only language. Small models run fine on the CPU.
        log.info("speech model on the CPU: CUDA is used by %s in this process", cuda_libs.cuda_owner())
        prov = "cpu"
        engine = engine_for(settings, prov)
    sub = entry["dirs"].get(prov)
    if sub is None:
        raise KeyError(f"model for language {settings.runtime.language!r} has no {prov!r} variant")
    if engine == "ort":
        from lcf.asr.nemo_ort import NemoStreamingORT
        return NemoStreamingORT(
            model_dir=settings.runtime.models_path / sub,
            file_suffix=entry.get("file_suffix", {}).get(prov, ".onnx"),
            provider=prov, num_threads=settings.asr.num_threads,
            chunk_s=settings.asr.chunk_ms / 1000, tail_pad_s=settings.asr.tail_pad_ms / 1000,
            name=entry.get("display_name", "asr"), languages=entry.get("languages"),
            decoding=decoding_for(settings), hotwords_score=settings.asr.hotwords_score,
        )
    return SherpaTransducerASR(
        model_dir=settings.runtime.models_path / sub,
        file_suffix=entry.get("file_suffix", {}).get(prov, ".onnx"),
        provider=prov, num_threads=settings.asr.num_threads,
        chunk_s=settings.asr.chunk_ms / 1000, tail_pad_s=settings.asr.tail_pad_ms / 1000,
        model_type=entry.get("model_type", "nemo_transducer"),
        name=entry.get("display_name", "asr"), languages=entry.get("languages"),
        decoding=decoding_for(settings), hotwords_score=settings.asr.hotwords_score,
    )


def decoding_for(settings) -> str:
    d = settings.asr.decoding
    if d == "auto":
        hot = settings.asr_model_entry().get("hotwords", False)   # custom words: verified models only
        return "modified_beam_search" if settings.vocabulary.enabled and hot else "greedy_search"
    return d
