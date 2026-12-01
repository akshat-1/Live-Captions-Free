"""The worker-process diarizer must give exactly the same frames as the in-process one."""
import numpy as np
import pytest

from lcf.config import load_settings


def _settings():
    s = load_settings()
    s.diar.provider = "cpu"
    path = s.runtime.models_path / s.models["diar"]["sortformer"]["file"]
    if not path.exists():
        pytest.skip("diarizer model not downloaded")
    return s


def test_worker_matches_inline():
    from lcf.diar.sortformer import build_from_settings
    from lcf.diar.worker import SubprocessDiarizer
    s = _settings()
    rng = np.random.default_rng(0)
    audio = (0.05 * rng.standard_normal(16000 * 4)).astype(np.float32)
    inline = build_from_settings(s)
    w = SubprocessDiarizer(s)
    try:
        assert w.pid and w.max_speakers == inline.max_speakers and w.latency_s == inline.latency_s
        a, b = [], []
        for i in range(0, audio.size, 8000):
            a += inline.feed(audio[i:i + 8000]); b += w.feed(audio[i:i + 8000])
        a += inline.flush(); b += w.flush()
        assert len(a) == len(b) > 0
        for x, y in zip(a, b):
            assert x.start_sample == y.start_sample and np.array_equal(x.probs, y.probs)
        assert w.step_ms
        w.reset()
        assert w.feed(np.zeros(160, np.float32)) == []
    finally:
        w.close()
    assert not w._proc.is_alive()
