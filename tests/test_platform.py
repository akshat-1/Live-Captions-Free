"""Cross-platform pieces: folders, process checks, resampling, capture selection, native helpers.
Tests marked for one OS run on that OS's CI runner (GitHub runners have no sound devices, so live
capture is checked for clean failure, not for audio)."""
import ctypes
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from lcf import platform
from lcf.sources.helpers import OUT_RATE, PcmWriter, Resampler
from lcf.sources.pw_discovery import PwNode

windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
macos = pytest.mark.skipif(sys.platform != "darwin", reason="macOS only")
linux = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")


def test_folders_are_per_user_and_named_lcf(tmp_path):
    for d in (platform.config_dir(), platform.cache_dir(), platform.data_dir(), platform.runtime_dir()):
        assert "lcf" in d.parts
    if not os.environ.get("LCF_MODELS_DIR"):
        assert platform.models_dir().parent == platform.cache_dir()


def test_settings_defaults_use_platform_folders():
    from lcf.config import load_settings
    s = load_settings()
    assert s.runtime.models_path == platform.models_dir()
    assert s.server.sessions_db == str(platform.data_dir() / "sessions.db")


def test_pid_alive_never_kills():
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert platform.pid_alive(p.pid)
        assert platform.pid_alive(p.pid)          # on Windows os.kill(pid, 0) would have killed it
        assert p.poll() is None
    finally:
        p.kill(); p.wait()
    assert not platform.pid_alive(p.pid)
    assert not platform.pid_alive(-1)


def test_rss_and_ffmpeg():
    assert platform.rss_mb() > 1
    exe = platform.ffmpeg()
    out = subprocess.run([exe, "-hide_banner", "-version"], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0 and "ffmpeg" in out.stdout.lower()


@pytest.mark.parametrize("rate,channels", [(48000, 2), (44100, 1), (16000, 1), (22050, 2)])
def test_resampler_keeps_speech_band_and_length(rate, channels):
    t = np.arange(rate * 2) / rate
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    hiss = 0.5 * np.sin(2 * np.pi * 11000 * t)            # above 8 kHz: would fold back to 5 kHz
    x = np.repeat(((tone + hiss) if rate > 16000 else tone)[:, None], channels, axis=1).astype(np.float32)
    rs = Resampler(rate, channels)
    out = np.concatenate([rs.process(x[i:i + 977].reshape(-1)) for i in range(0, x.shape[0], 977)])
    assert abs(out.size - 2 * OUT_RATE) < 40                # chunking doesn't lose or add samples
    spec = np.abs(np.fft.rfft(out[2000:2000 + 16000]))
    f = np.fft.rfftfreq(16000, 1 / OUT_RATE)
    assert spec[np.argmin(abs(f - 440))] > 1000
    if rate > 16000:
        alias = spec[(f > 4900) & (f < 5100)].max()        # 16000 - 11000
        assert alias < 0.01 * spec[np.argmin(abs(f - 440))]


def test_pcm_writer_pads_gaps_to_real_time():
    import io
    buf = io.BytesIO()
    w = PcmWriter(buf, max_gap_s=0.05)
    w.write(np.ones(160, np.float32))
    time.sleep(0.3)
    w.pad()
    n = len(buf.getvalue()) // 4
    assert 0.2 * OUT_RATE < n < 0.35 * OUT_RATE           # silence fills most of the 0.3 s gap


def _node(pid, name, state="running", title=""):
    return PwNode(node_id=pid, serial=pid, media_class="Stream/Output/Audio", node_name=name, app_name=name,
                  pid=pid, binary=name + ".exe", media_name=title, state=state)


def test_capture_on_windows_and_mac_picks_app_and_browser(monkeypatch):
    from lcf.sources import capture
    apps = [_node(10, "Spotify", "idle"), _node(11, "Spotify"), _node(20, "firefox"), _node(30, "msedge", "idle")]
    monkeypatch.setattr(capture, "list_apps", lambda: apps)
    monkeypatch.setattr(platform, "LINUX", False)
    monkeypatch.setattr(platform, "WINDOWS", True)
    assert capture.find_app("spotify").pid == 11           # the one playing
    assert capture.find_app("20").app_name == "firefox"
    node, cands = capture.find_tab("Some video - YouTube", "Firefox")
    assert node.pid == 20 and {c.pid for c in cands} == {20}
    node, _ = capture.find_tab("x", "")                      # unknown browser: any playing one
    assert node.pid == 20
    src = capture.app_source(node, stream_id="tab", tab_title="Some video")
    assert src.label == "tab: Some video"
    monkeypatch.setattr(platform, "pid_alive", lambda pid: True)
    cmd = src.command()
    assert cmd[-2:] == ["--pid", "20"] and "lcf.sources.helpers.win_loopback" in cmd
    mic = capture.mic_source("USB Mic")
    assert mic.channel == "local" and "lcf.sources.helpers.sd_mic" in mic.command()


def test_helper_app_source_follows_the_app_to_a_new_process(monkeypatch):
    from lcf.sources import capture
    monkeypatch.setattr(platform, "LINUX", False)
    monkeypatch.setattr(platform, "MACOS", True)
    monkeypatch.setattr(platform, "WINDOWS", False)
    src = capture.app_source(_node(40, "zoom.us"))
    monkeypatch.setattr(platform, "pid_alive", lambda pid: pid == 41)
    monkeypatch.setattr(capture, "find_app", lambda sel: _node(41, "zoom.us") if "zoom" in sel else None)
    cmd = src.command()
    assert "lcf.sources.helpers.mac_sck" in cmd and cmd[-1] == "41"
    monkeypatch.setattr(capture, "find_app", lambda sel: None)
    monkeypatch.setattr(platform, "pid_alive", lambda pid: False)
    with pytest.raises(OSError):
        src.command()


def test_windows_structures_match_the_sdk():
    from lcf.sources.helpers import win_loopback as W
    assert ctypes.sizeof(W.WAVEFORMATEX) == 18
    assert ctypes.sizeof(W.AUDIOCLIENT_ACTIVATION_PARAMS) == 12
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(W.PROPVARIANT) == 24
    params, pv = W.activation_params(1234)
    assert pv.vt == W.VT_BLOB and pv.blob.cbSize == 12
    raw = ctypes.string_at(pv.blob.pBlobData, 12)
    assert int.from_bytes(raw[4:8], "little") == 1234
    f = W.float_format(16000, 1)
    assert (f.nBlockAlign, f.nAvgBytesPerSec, f.wBitsPerSample) == (4, 64000, 32)


def test_passthrough_style_bits():
    from lcf.overlay.passthrough import WS_EX_LAYERED, WS_EX_TRANSPARENT, ex_style
    s = ex_style(0, True)
    assert s & WS_EX_TRANSPARENT and s & WS_EX_LAYERED
    assert not ex_style(s, False) & WS_EX_TRANSPARENT and ex_style(s, False) & WS_EX_LAYERED


def _helper(module, *args, timeout=40):
    return subprocess.run(platform.python_module_cmd(module, *args), capture_output=True, timeout=timeout)


@windows
def test_windows_com_interfaces_load_and_sessions_list():
    from lcf.sources import capture
    from lcf.sources.helpers import win_loopback as W
    W._interfaces()                                        # comtypes accepts every declaration
    try:
        apps = capture.list_apps()                          # runners may have no output device
        assert isinstance(apps, list)
    except OSError:
        pass


@windows
def test_windows_loopback_helper_exits_cleanly_for_a_gone_process():
    p = subprocess.Popen([sys.executable, "-c", "pass"]); p.wait()
    r = _helper("lcf.sources.helpers.win_loopback", "--pid", str(p.pid))
    assert r.returncode in (0, 1), r.stderr                # ended / clear error, never a hang or crash
    if r.returncode == 1:
        assert b"capture failed" in r.stderr


@macos
def test_macos_lists_apps_and_helper_fails_cleanly_without_permission():
    from lcf.sources import capture
    apps = capture.list_apps()
    assert isinstance(apps, list)
    r = _helper("lcf.sources.helpers.mac_sck", "--pid", str(os.getpid()), timeout=60)
    assert r.returncode in (0, 1), r.stderr


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="PortAudio mic is for Windows / macOS")
def test_mic_helper_lists_or_reports_no_device():
    r = _helper("lcf.sources.helpers.sd_mic", "--list")
    assert r.returncode in (0, 1)
    if r.returncode == 1:
        assert b"microphone failed" in r.stderr


@linux
def test_linux_still_uses_pipewire():
    from lcf.sources import capture
    from lcf.sources.pipewire_app import MicSource, PipeWireAppSource
    assert isinstance(capture.mic_source(), MicSource)
    assert isinstance(capture.app_source_by_name("firefox"), PipeWireAppSource)
    assert capture.backend() == "PipeWire"
