"""lcf-daemon end to end with fake models: security checks, browser audio in, captions out,
control ops, saved session and exports."""
import asyncio
import json
import socket
import threading
import time

import numpy as np
import pytest
from websockets.exceptions import InvalidStatus
from websockets.sync.client import connect

from lcf.config import load_settings
from lcf.engine import Engine
from lcf.export import export, list_sessions
from lcf.server.daemon import Daemon, host_allowed, origin_allowed
from test_hot_switch import FakeASR, FakeDiar, FakeVAD


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


@pytest.fixture
def daemon(tmp_path):
    port = _free_port()
    s = load_settings(server={"port": port, "sessions_db": str(tmp_path / "s.db")})
    eng = Engine(s, [], [], asr=FakeASR(), diar_factory=FakeDiar, vad_factory=FakeVAD, persistent=True)
    d = Daemon(s, engine=eng, title="test")
    ready = threading.Event()
    th = threading.Thread(target=lambda: asyncio.run(d.serve(ready)), daemon=True)
    th.start()
    assert ready.wait(10)
    yield d, port, tmp_path / "s.db"
    d.stop()
    th.join(10)


def _recv_until(ws, pred, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        m = json.loads(ws.recv(timeout=max(0.05, end - time.monotonic())))
        if pred(m):
            return m
    raise TimeoutError


def test_origin_and_host_rules():
    pats = ["moz-extension://*", "chrome-extension://*"]
    assert origin_allowed(None, pats) and origin_allowed("moz-extension://abc", pats)
    assert not origin_allowed("https://evil.example", pats) and not origin_allowed("null", pats)
    assert host_allowed("127.0.0.1:8765") and host_allowed("localhost:1") and not host_allowed("evil.com:8765")


def test_web_pages_cannot_connect(daemon):
    _, port, _ = daemon
    with pytest.raises(InvalidStatus):
        connect(f"ws://127.0.0.1:{port}/events", origin="https://evil.example", open_timeout=3)
    with connect(f"ws://127.0.0.1:{port}/events", origin="moz-extension://x", open_timeout=3) as ws:
        assert json.loads(ws.recv(timeout=3))["type"] == "hello"


def test_browser_audio_to_captions_session_and_export(daemon):
    d, port, db = daemon
    with connect(f"ws://127.0.0.1:{port}/events", open_timeout=3) as ev, \
            connect(f"ws://127.0.0.1:{port}/events", open_timeout=3) as other, \
            connect(f"ws://127.0.0.1:{port}/ingest", origin="chrome-extension://abc", open_timeout=3) as ing:
        assert json.loads(ev.recv(timeout=3))["type"] == "hello"
        json.loads(other.recv(timeout=3))
        ing.send(json.dumps({"label": "Demo video", "sample_rate": 16000}))
        sid = json.loads(ing.recv(timeout=5))["stream_id"]
        feeds = _recv_until(ev, lambda m: m.get("type") == "feeds" and m["feeds"])
        assert feeds["feeds"][0]["label"] == "tab: Demo video"
        chunk = np.full(1600, 0.1, np.float32).tobytes()          # 100 ms
        for _ in range(40):                                        # 4 s of "speech"
            ing.send(chunk)
            time.sleep(0.01)
        c = _recv_until(ev, lambda m: m.get("type") == "commit" and m["stream_id"] == sid)
        assert c["speaker"].startswith("SPEAKER_")
        # a control op from one client reaches the others as a ui command
        ev.send(json.dumps({"op": "ui", "action": "toggle", "id": 7}))
        assert _recv_until(other, lambda m: m.get("type") == "ui")["action"] == "toggle"
        assert _recv_until(ev, lambda m: m.get("type") == "reply" and m["id"] == 7)["ok"]
        # unknown ops fail cleanly
        ev.send(json.dumps({"op": "nope", "id": 8}))
        assert not _recv_until(ev, lambda m: m.get("type") == "reply" and m["id"] == 8)["ok"]
        ing.close()                                                # tab stopped -> feed removed
        _recv_until(ev, lambda m: m.get("type") == "feeds" and not m["feeds"])
    d.stop()
    time.sleep(1.0)
    d.sqlite.close()
    rows = list_sessions(db)
    assert rows and rows[0]["lines"] > 0 and "Demo video" in rows[0]["feeds"]
    srt = export(db, "srt")
    assert srt.startswith("1\n00:00:0") and " --> " in srt and "SPEAKER_" in srt
    vtt = export(db, "vtt")
    assert vtt.startswith("WEBVTT") and "<v SPEAKER_" in vtt
    md = export(db, "md")
    assert md.startswith("# test") and "**SPEAKER_" in md


def test_slow_client_queue_is_bounded():
    from lcf.server.daemon import _Client

    class Dummy:
        pass
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    c = _Client(Dummy(), cap=10)
    for i in range(5):
        c.push("commit", f"c{i}")
    for i in range(100):
        c.push("tentative", f"t{i}")
    assert len(c.q) == 10
    assert [m for k, m in c.q if k == "commit"] == [f"c{i}" for i in range(5)]   # commits kept
    loop.close()


def test_discovery_tells_lcf_daemon_from_other_programs(daemon, tmp_path, monkeypatch):
    from lcf.server import discover
    _, port, _ = daemon
    assert discover.is_lcf_daemon("127.0.0.1", port)
    assert not discover.port_free("127.0.0.1", port)
    other = socket.socket(); other.bind(("127.0.0.1", 0)); other.listen(1)   # e.g. archlens on 8765
    try:
        assert not discover.is_lcf_daemon("127.0.0.1", other.getsockname()[1], timeout=0.5)
    finally:
        other.close()
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert discover.read() is None
    discover.write(port)
    assert discover.read() == port and discover.client_port(None, 8765) == port
    assert discover.client_port(9999, 8765) == 9999           # an explicit --port wins
    discover.clear()
    assert discover.read() is None
