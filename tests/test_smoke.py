"""End-to-end smoke test with the real models on the CPU (any OS). Opt-in: LCF_SMOKE=1 and
`lcf-models fetch --cpu-only` first. CI runs it on Linux, Windows and macOS.

1. engine: caption a test recording (speech model + VAD + diarizer + speaker voices), check accuracy
2. daemon: start `lcf-daemon` as a real process, attach the file over its WebSocket, get captions
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from lcf import platform

pytestmark = pytest.mark.skipif(os.environ.get("LCF_SMOKE") != "1", reason="set LCF_SMOKE=1 (needs models)")

WAVS = platform.models_dir() / "nemotron-160ms-int8" / "test_wavs"


def _words(s: str) -> list[str]:
    return re.sub(r"[^a-z' ]", " ", s.lower()).split()


def wer(ref: str, hyp: str) -> float:
    r, h = _words(ref), _words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(1, len(r))


def _truth(name: str) -> str:
    for line in (WAVS / "trans.txt").read_text().splitlines():
        if line.startswith(name):
            return line.split(" ", 1)[1]
    raise KeyError(name)


def test_engine_captions_a_recording_on_cpu(tmp_path):
    from lcf.config import load_settings
    from lcf.engine import Engine
    from lcf.events import Commit
    from lcf.sources.replay import FileReplaySource
    s = load_settings(asr={"provider": "cpu"}, diar={"provider": "cpu"})
    s.server.sessions_db = str(tmp_path / "voices.db")
    got: list = []

    class Sink:
        def emit(self, ev):
            got.append(ev)

        def close(self):
            pass

    t0 = time.monotonic()
    eng = Engine(s, [FileReplaySource(WAVS / "1.wav", speed=0)], [Sink()])
    eng.run()
    lines: dict = {}                                  # a line is updated in place as it grows (seg_id)
    for e in got:
        if isinstance(e, Commit):
            lines[e.seg_id] = e
    commits = list(lines.values())
    text = " ".join(c.text for c in commits)
    err = wer(_truth("1.wav"), text)
    print(f"\n{platform.NAME}: {len(commits)} lines in {time.monotonic() - t0:.1f} s, WER {err:.1%}: {text}")
    assert commits and all(c.speaker.startswith("SPEAKER_") for c in commits)
    assert err < 0.15


def test_daemon_process_attach_file_and_caption(tmp_path):
    from websockets.sync.client import connect
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    p = subprocess.Popen([sys.executable, "-m", "lcf.cli.daemon", "--cpu", "--no-save", "--port", "8790"],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    port, lines = None, []
    try:
        deadline = time.monotonic() + 300
        while port is None and time.monotonic() < deadline:
            line = p.stdout.readline()
            if not line:
                break
            lines.append(line)
            m = re.search(r"ready on ws://[\d.]+:(\d+)", line)
            if m:
                port = int(m.group(1))
        assert port, "daemon did not start:\n" + "".join(lines[-30:])
        for _ in range(40):                               # "ready" is printed just before listening
            try:
                connect(f"ws://127.0.0.1:{port}/events", open_timeout=5).close()
                break
            except OSError:
                time.sleep(0.5)
        with connect(f"ws://127.0.0.1:{port}/events", open_timeout=20) as ws:
            hello = json.loads(ws.recv(timeout=20))
            assert hello.get("schema") == "lcf.v1"
            ws.send(json.dumps({"op": "attach", "id": 1, "kind": "file", "path": str(WAVS / "0.wav"),
                                "speed": 1.0}))
            segs: dict = {}
            texts, reply = [], None
            end = time.monotonic() + 240
            while time.monotonic() < end:
                m = json.loads(ws.recv(timeout=60))
                if m.get("id") == 1:
                    reply = m
                    assert m.get("ok", True) and not m.get("error"), m
                if m.get("type") == "commit":
                    segs[m["seg_id"]] = m["text"]
                    texts = list(segs.values())
                if m.get("type") == "feeds" and texts and not m.get("feeds"):
                    break                               # file finished and was removed
                if texts and wer(_truth("0.wav"), " ".join(texts)) < 0.2:
                    break
            assert reply is not None
            err = wer(_truth("0.wav"), " ".join(texts))
            print(f"\ndaemon on {platform.NAME}: WER {err:.1%}: {' '.join(texts)}")
            assert err < 0.2
            ws.send(json.dumps({"op": "status", "id": 2}))
            while True:
                m = json.loads(ws.recv(timeout=20))
                if m.get("id") == 2:
                    assert "feeds" in (m.get("result") or {})
                    break
    finally:
        p.terminate()
        try:
            p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            p.kill()
