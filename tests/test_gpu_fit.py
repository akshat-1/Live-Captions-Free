"""The engine places models by profile and moves them to the CPU when the GPU lacks room, instead
of crashing in ONNX Runtime."""
import pytest

import lcf.engine as eng
from lcf.config import load_settings


@pytest.fixture(params=[eng.ASR_GPU_MB, eng.ASR_GPU_MB_ORT], ids=["sherpa", "ort"])
def asr_mb(request, monkeypatch):
    monkeypatch.setattr(eng, "asr_gpu_mb", lambda s: request.param)
    return request.param


def _run(monkeypatch, free_mb, **over):
    monkeypatch.setattr(eng, "gpu_free_mb", lambda: (free_mb, ["python (pid 1, 3500 MB)"]))
    notes: list[str] = []
    s = load_settings(asr={"provider": "cuda"}, diar={"provider": "cuda"}, **over)
    out = eng.apply_profile(s, notes)
    return s, out, notes


def test_enough_memory_keeps_gpu(monkeypatch, asr_mb):
    s, out, notes = _run(monkeypatch, asr_mb + eng.DIAR_GPU_MB)
    assert out.asr.provider == "cuda" and out.diar.provider == "cuda" and not notes


def test_room_for_asr_only_moves_diarizer(monkeypatch, asr_mb):
    _, out, notes = _run(monkeypatch, asr_mb + eng.DIAR_GPU_MB - 100)
    assert out.asr.provider == "cuda" and out.diar.provider == "cpu"
    assert "diarizer" in notes[0] and "speech model" not in notes[0]
    # the CPU diarizer is slower: more threads, and fusion waits longer for it (keeps accuracy)
    assert out.diar.num_threads >= eng.CPU_DIAR_THREADS and out.fusion.max_wait_ms >= eng.CPU_DIAR_MAX_WAIT_MS


def test_little_memory_moves_asr_keeps_small_diarizer(monkeypatch, asr_mb):
    s, out, notes = _run(monkeypatch, 1000)
    assert out.asr.provider == "cpu" and out.asr.num_threads >= 4 and out.diar.provider == "cuda"
    assert "pid 1" in notes[0] and "lag" in notes[0]
    assert s.asr.provider == "cuda"            # caller's settings untouched


def test_no_memory_moves_both(monkeypatch, asr_mb):
    _, out, notes = _run(monkeypatch, 300)
    assert out.asr.provider == "cpu" and out.diar.provider == "cpu"


def test_no_nvidia_smi_changes_nothing(monkeypatch):
    monkeypatch.setattr(eng, "gpu_free_mb", lambda: None)
    s = load_settings(asr={"provider": "cuda"})
    assert eng.apply_profile(s, []) is s


@pytest.mark.parametrize("profile,asr,diar", [("gpu", "cuda", "cuda"), ("gpu-lite", "cuda", "cpu"),
                                               ("cpu", "cpu", "cpu")])
def test_profiles_place_models(monkeypatch, profile, asr, diar):
    monkeypatch.setattr(eng, "gpu_free_mb", lambda: (6000.0, []))
    s, out, notes = _run(monkeypatch, 6000.0, runtime={"profile": profile})
    assert (out.asr.provider, out.diar.provider) == (asr, diar) and not notes
    if profile == "gpu-lite":
        assert out.fusion.max_wait_ms >= eng.CPU_DIAR_MAX_WAIT_MS
    if profile == "gpu":
        assert out.fusion.max_wait_ms == s.fusion.max_wait_ms


def test_forced_gpu_profile_still_respects_free_memory(monkeypatch, asr_mb):
    _, out, notes = _run(monkeypatch, 300, runtime={"profile": "gpu"})
    assert out.asr.provider == "cpu" and out.diar.provider == "cpu" and notes


def test_unknown_profile_is_an_error(monkeypatch):
    with pytest.raises(ValueError):
        _run(monkeypatch, 6000, runtime={"profile": "turbo"})
