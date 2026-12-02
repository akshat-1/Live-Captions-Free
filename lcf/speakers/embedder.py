"""Voice fingerprints (speaker embeddings) on the CPU via sherpa-onnx.

Model: NeMo TitaNet-small. Chosen on AMI meetings (docs/results.md): from 6 s of a person's
clean speech it named all returning speakers correctly with no stranger accepted, ~40 ms each.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
SR = 16000


class SpeakerEmbedder:
    def __init__(self, model_path: str | Path, num_threads: int = 2) -> None:
        import sherpa_onnx as so
        cfg = so.SpeakerEmbeddingExtractorConfig(model=str(model_path), num_threads=num_threads,
                                                 provider="cpu")
        self._ex = so.SpeakerEmbeddingExtractor(cfg)
        self.dim = int(self._ex.dim)

    def embed(self, samples: np.ndarray) -> np.ndarray:
        """Unit-length fingerprint of 16 kHz mono float32 audio."""
        st = self._ex.create_stream()
        st.accept_waveform(SR, np.ascontiguousarray(samples, dtype=np.float32))
        st.input_finished()
        v = np.asarray(self._ex.compute(st), dtype=np.float32)
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v


def build_from_settings(settings) -> SpeakerEmbedder | None:
    sp = settings.speakers
    if not sp.enabled:
        return None
    path = settings.runtime.models_path / sp.model
    if not path.exists():
        log.warning("speaker naming off: voice model missing (%s) - run `lcf-models fetch`", path)
        return None
    return SpeakerEmbedder(path, sp.num_threads)
