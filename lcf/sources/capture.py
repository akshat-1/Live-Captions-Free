"""One capture API for every OS: which apps play audio, which microphones exist, and sources for them.

  Linux    PipeWire (pw-dump / pw-record): one app's own stream; a browser tab's own stream
  Windows  WASAPI process loopback (helper process): one app (with its child processes)
  macOS    ScreenCaptureKit (helper process): one app
  mic      PipeWire on Linux, PortAudio (sounddevice) on Windows / macOS

Apps and mics are described with the same `PwNode` record everywhere (on Windows / macOS the
"serial" is the process id), so the daemon, CLI and matching code are OS-independent.
Browser tabs: only PipeWire exposes each tab as its own stream; on Windows / macOS a tab is
captured as its whole browser (all its tabs), and the Chrome extension's tab capture is exact
on every OS.
"""
from __future__ import annotations

import logging

from lcf import platform
from lcf.sources.base import SubprocessPCMSource
from lcf.sources.pw_discovery import PwNode, _norm

log = logging.getLogger(__name__)

BROWSERS = ("firefox", "firedragon", "librewolf", "waterfox", "zen", "floorp", "chrome", "chromium", "msedge",
            "edge", "brave", "vivaldi", "opera", "arc", "safari")

# ---- discovery ---------------------------------------------------------------------------------


def _win_apps() -> list[PwNode]:
    """Processes with an audio session on the default output device (pycaw)."""
    from pycaw.pycaw import AudioUtilities
    seen: dict[int, PwNode] = {}
    try:
        sessions = AudioUtilities.GetAllSessions()
    except Exception as e:                                  # COMError: no output device at all
        log.warning("no audio output device to list apps from (%s)", e)
        return []
    for s in sessions:
        proc = getattr(s, "Process", None)
        if proc is None:                                    # "System Sounds"
            continue
        try:
            pid, exe = proc.pid, proc.name()
        except Exception:
            continue
        try:
            active = s._ctl.GetState() == 1                 # AudioSessionStateActive
        except Exception:
            active = False
        name = exe.rsplit(".", 1)[0]
        title = (getattr(s, "DisplayName", "") or "").strip()
        if title.startswith("@"):                           # resource string, not a real name
            title = ""
        node = seen.get(pid)
        if node is None or active:
            seen[pid] = PwNode(node_id=pid, serial=pid, media_class="Stream/Output/Audio", node_name=name,
                               app_name=name, pid=pid, binary=exe, media_name=title,
                               state="running" if active else "idle")
    return sorted(seen.values(), key=lambda n: (n.state != "running", n.app_name.lower()))


def _mac_apps() -> list[PwNode]:
    """Regular (Dock) applications; macOS can't tell which ones are playing sound right now."""
    from AppKit import NSWorkspace
    out = []
    for a in NSWorkspace.sharedWorkspace().runningApplications():
        if a.activationPolicy() != 0:                       # NSApplicationActivationPolicyRegular
            continue
        pid = int(a.processIdentifier())
        name = str(a.localizedName() or "")
        exe = str(a.executableURL().lastPathComponent()) if a.executableURL() else name
        out.append(PwNode(node_id=pid, serial=pid, media_class="Stream/Output/Audio", node_name=name,
                          app_name=name, pid=pid, binary=exe, media_name="", state="running"))
    return sorted(out, key=lambda n: n.app_name.lower())


def _sd_mics() -> tuple[list[PwNode], str | None]:
    from lcf.sources.helpers.sd_mic import list_inputs
    devs, default = list_inputs()
    nodes = [PwNode(node_id=d["index"], serial=d["index"], media_class="Audio/Source", node_name=d["name"],
                    app_name="", pid=None, binary="", media_name="", state="idle", description=d["name"])
             for d in devs]
    dname = next((d["name"] for d in devs if d["index"] == default), None)
    return nodes, dname


def list_apps() -> list[PwNode]:
    if platform.WINDOWS:
        return _win_apps()
    if platform.MACOS:
        return _mac_apps()
    from lcf.sources import pw_discovery
    return pw_discovery.list_apps()


def list_mics() -> tuple[list[PwNode], str | None]:
    if platform.WINDOWS or platform.MACOS:
        return _sd_mics()
    from lcf.sources import pw_discovery
    return pw_discovery.list_mics()


def find_app(selector: str) -> PwNode | None:
    if platform.LINUX:
        from lcf.sources import pw_discovery
        return pw_discovery.find_app(selector)
    apps = list_apps()
    hits = [n for n in apps if n.matches(selector)]
    return next((n for n in hits if n.state == "running"), hits[0] if hits else None)


def _browser_of(node: PwNode) -> str:
    return _norm(node.binary or node.app_name)


def find_tab(title: str, browser: str = "") -> tuple[PwNode | None, list[PwNode]]:
    """Linux: the tab's own stream. Windows / macOS: the browser process playing audio."""
    if platform.LINUX:
        from lcf.sources import pw_discovery
        return pw_discovery.find_tab(title, browser)
    apps = list_apps()
    b = _norm(browser)
    cands = [n for n in apps if any(x in _browser_of(n) for x in BROWSERS)]
    if b:
        cands = [n for n in cands if b in _browser_of(n) or _browser_of(n) in b] or cands
    playing = [n for n in cands if n.state == "running"] or cands
    return (playing[0] if len(playing) >= 1 else None), cands


# ---- sources -----------------------------------------------------------------------------------


class HelperAppSource(SubprocessPCMSource):
    """One app's audio through the OS helper (Windows / macOS). Restarts follow the app: if its
    process ends, the next process with the same name is picked up (browser restart, new call)."""
    restart_on_exit = True
    restart_delay_s = 1.0

    def __init__(self, node: PwNode, stream_id: str = "app", tab_title: str | None = None,
                 browser: str = "") -> None:
        super().__init__(stream_id=stream_id, channel="remote",
                         label=f"tab: {tab_title}" if tab_title else node.label,
                         block_ms=20, pace=0.0, realtime=True)
        self.node = node
        self.tab_title, self.browser = tab_title, browser

    def command(self) -> list[str]:
        node = self.node
        if not platform.pid_alive(node.pid or -1):
            node = (find_tab(self.tab_title, self.browser)[0] if self.tab_title
                    else find_app(node.app_name or node.binary))
            if node is None:
                raise OSError(f"{self.node.app_name or self.node.binary} is not running")
            self.node = node
        module = "lcf.sources.helpers.win_loopback" if platform.WINDOWS else "lcf.sources.helpers.mac_sck"
        return platform.python_module_cmd(module, "--pid", str(node.pid))


class SoundDeviceMicSource(SubprocessPCMSource):
    """The user's microphone through PortAudio (Windows / macOS), always labelled as the user."""
    restart_on_exit = True

    def __init__(self, target: str | None = None, stream_id: str = "mic", block_ms: int = 20) -> None:
        super().__init__(stream_id=stream_id, channel="local", label=f"mic: {target or 'default'}",
                         block_ms=block_ms, pace=0.0, realtime=True)
        self.target = target

    def command(self) -> list[str]:
        args = ["--device", self.target] if self.target else []
        return platform.python_module_cmd("lcf.sources.helpers.sd_mic", *args)


def app_source(node: PwNode, stream_id: str = "app", tab_title: str | None = None, browser: str = ""):
    if platform.LINUX:
        from lcf.sources.pipewire_app import PipeWireAppSource
        src = PipeWireAppSource(str(node.serial), stream_id=stream_id, tab_title=tab_title, browser=browser)
        src.node = node
        if not tab_title:
            src.label = node.label
        return src
    return HelperAppSource(node, stream_id=stream_id, tab_title=tab_title, browser=browser)


def app_source_by_name(selector: str, stream_id: str = "app"):
    """Source for an app given by name / pid; on Linux it may wait for the app to start playing."""
    if platform.LINUX:
        from lcf.sources.pipewire_app import PipeWireAppSource
        return PipeWireAppSource(selector, stream_id=stream_id)
    node = find_app(selector)
    if node is None:
        raise LookupError(f"no application matching {selector!r} is running")
    return HelperAppSource(node, stream_id=stream_id)


def mic_source(name: str | None = None, stream_id: str = "mic"):
    name = None if name in (None, "", "default") else str(name)
    if platform.LINUX:
        from lcf.sources.pipewire_app import MicSource
        return MicSource(name, stream_id=stream_id)
    return SoundDeviceMicSource(name, stream_id=stream_id)


def backend() -> str:
    return {"windows": "WASAPI process loopback", "macos": "ScreenCaptureKit"}.get(platform.NAME, "PipeWire")

