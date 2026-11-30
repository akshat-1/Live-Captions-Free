"""End-to-end: replay a real speech clip through VAD + ASR (CPU int8) and check the captions.
Skipped when the models are not downloaded."""
import os
from pathlib import Path

import pytest

from lcf.config import load_settings

S = load_settings(asr={"provider": "cpu"}, diar={"enabled": False})
WAV = S.runtime.models_path / "nemotron-160ms-int8" / "test_wavs" / "0.wav"
need = [WAV, S.runtime.models_path / "nemotron-160ms-int8" / "encoder.int8.onnx",
        S.runtime.models_path / S.models["vad"]["silero"]["file"]]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in need), reason="models not downloaded")


def test_replay_produces_committed_caption(tmp_path):
    from lcf.engine import Engine
    from lcf.events import Commit, Status, Tentative
    from lcf.sinks.jsonl import MemorySink
    from lcf.sources.replay import FileReplaySource

    mem = MemorySink()
    eng = Engine(S, [FileReplaySource(WAV, speed=0)], [mem])
    eng.run(max_seconds=120)
    commits = {}
    for e in mem.events:
        if isinstance(e, Commit):
            commits[e.seg_id] = e
    text = " ".join(c.text for c in commits.values()).lower()
    assert "nightfall" in text and "yellow lamps" in text
    assert all(c.speaker == "SPEAKER_??" for c in commits.values())   # no diarizer in this test
    assert any(isinstance(e, Tentative) for e in mem.events)
    assert any(isinstance(e, Status) for e in mem.events)
    from lcf.events import Activity
    acts = [e for e in mem.events if isinstance(e, Activity)]
    assert acts and acts[0].state == "start" and acts[-1].state == "end"
    first_text = next(e for e in mem.events if isinstance(e, Tentative) and e.text)
    assert acts[0].seq < first_text.seq                    # the marker comes before any words
    assert not eng.errors
