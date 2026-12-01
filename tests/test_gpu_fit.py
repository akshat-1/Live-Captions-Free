"""The engine moves models to the CPU when the GPU lacks room, instead of crashing in ONNX Runtime."""
import lcf.engine as eng
from lcf.config import load_settings


def _run(monkeypatch, free_mb):
    monkeypatch.setattr(eng, "gpu_free_mb", lambda: (free_mb, ["python (pid 1, 3500 MB)"]))
    notes: list[str] = []
    s = load_settings(asr={"provider": "cuda"}, diar={"provider": "cuda"})
    out = eng.fit_to_gpu(s, notes)
    return s, out, notes


def test_enough_memory_keeps_gpu(monkeypatch):
    s, out, notes = _run(monkeypatch, 5000)
    assert out is s and out.asr.provider == "cuda" and out.diar.provider == "cuda" and not notes


def test_room_for_asr_only_moves_diarizer(monkeypatch):
    _, out, notes = _run(monkeypatch, 2800)
    assert out.asr.provider == "cuda" and out.diar.provider == "cpu"
    assert "diarizer" in notes[0] and "speech model" not in notes[0]


def test_little_memory_moves_asr_keeps_small_diarizer(monkeypatch):
    s, out, notes = _run(monkeypatch, 1000)
    assert out.asr.provider == "cpu" and out.asr.num_threads >= 4 and out.diar.provider == "cuda"
    assert "pid 1" in notes[0] and "lag" in notes[0]
    assert s.asr.provider == "cuda"            # caller's settings untouched


def test_no_memory_moves_both(monkeypatch):
    _, out, notes = _run(monkeypatch, 300)
    assert out.asr.provider == "cpu" and out.diar.provider == "cpu"


def test_no_nvidia_smi_changes_nothing(monkeypatch):
    monkeypatch.setattr(eng, "gpu_free_mb", lambda: None)
    s = load_settings(asr={"provider": "cuda"})
    assert eng.fit_to_gpu(s, []) is s
