"""Follow the attached app's window so the caption bar sits at the bottom of the video.

Wayland hides other windows' positions from apps, but KWin can run a small script that watches the
windows of one process (or app class) and calls us back over D-Bus with their geometry whenever
they move, resize, go fullscreen or get minimised. Other desktops: no docking (the bar stays where
the user put it).
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtDBus import QDBusConnection

log = logging.getLogger(__name__)
SERVICE, PATH, IFACE = "org.lcf.Overlay", "/dock", "org.lcf.Overlay"
PLUGIN = "lcf-overlay-dock"

SCRIPT = r"""
var PID = %(pid)d, APP = %(app)s;
function mine(w) {
    if (!w || !w.normalWindow) return false;
    if (PID > 0 && w.pid === PID) return true;
    var c = String(w.resourceClass || "").toLowerCase(), n = String(w.resourceName || "").toLowerCase();
    return APP !== "" && (c === APP || n === APP || c.indexOf(APP) >= 0);
}
function rep(w, gone) {
    var g = w.frameGeometry;
    callDBus("%(svc)s", "%(path)s", "%(iface)s", "update", JSON.stringify({
        id: String(w.internalId), x: g.x, y: g.y, w: g.width, h: g.height, fs: w.fullScreen,
        min: w.minimized, active: w.active, gone: !!gone }));
}
function hook(w) {
    if (!mine(w)) return;
    rep(w, false);
    w.frameGeometryChanged.connect(function () { rep(w, false); });
    w.fullScreenChanged.connect(function () { rep(w, false); });
    w.minimizedChanged.connect(function () { rep(w, false); });
    w.activeChanged.connect(function () { rep(w, false); });
    w.closed.connect(function () { rep(w, true); });
}
workspace.windowList().forEach(hook);
workspace.windowAdded.connect(hook);
"""


def _qdbus() -> str | None:
    return shutil.which("qdbus6") or shutil.which("qdbus")


class WindowTracker(QObject):
    """Emits `changed(rect | None)` with the window the bar should dock to:
    (x, y, w, h, fullscreen) in screen coordinates, or None (no window / minimised)."""
    changed = Signal(object)

    def __init__(self) -> None:
        super().__init__()
        self.wins: dict[str, dict] = {}
        self.target: tuple[int, str] | None = None
        self._script: str | None = None
        self.available = bool(_qdbus()) and os.environ.get("XDG_CURRENT_DESKTOP", "").upper().find("KDE") >= 0
        if self.available:
            bus = QDBusConnection.sessionBus()
            ok = bus.registerService(SERVICE) and bus.registerObject(
                PATH, IFACE, self, QDBusConnection.ExportAllSlots)
            if not ok:
                log.info("window docking off (D-Bus name %s busy?)", SERVICE)
                self.available = False

    @Slot(str)
    def update(self, payload: str) -> None:
        try:
            w = json.loads(payload)
        except ValueError:
            return
        if w.get("gone"):
            self.wins.pop(w["id"], None)
        else:
            old = self.wins.get(w["id"], {})
            w["t_active"] = time.monotonic() if w.get("active") else old.get("t_active", 0.0)
            self.wins[w["id"]] = w
        self.changed.emit(self.best())

    def best(self):
        live = [w for w in self.wins.values() if not w.get("min")]
        if not live:
            return None
        w = max(live, key=lambda w: (bool(w.get("fs")), w.get("t_active", 0.0), w["w"] * w["h"]))
        return (w["x"], w["y"], w["w"], w["h"], bool(w.get("fs")))

    def follow(self, pid: int | None, app: str) -> None:
        """Track the windows of this process / app (None, "" = stop)."""
        tgt = (int(pid or 0), (app or "").lower())
        if tgt == self.target or not self.available:
            return
        self._unload()
        self.target = tgt
        self.wins.clear()
        self.changed.emit(None)
        if tgt == (0, ""):
            return
        js = SCRIPT % {"pid": tgt[0], "app": json.dumps(tgt[1]), "svc": SERVICE, "path": PATH, "iface": IFACE}
        f = tempfile.NamedTemporaryFile("w", suffix=".js", prefix="lcf-dock-", delete=False)
        f.write(js)
        f.close()
        self._script = f.name
        q = _qdbus()
        try:
            sid = subprocess.run([q, "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting.loadScript",
                                  f.name, PLUGIN], capture_output=True, text=True, timeout=5).stdout.strip()
            subprocess.run([q, "org.kde.KWin", f"/Scripting/Script{sid}", "org.kde.kwin.Script.run"],
                           capture_output=True, timeout=5)
            log.info("docking to windows of pid %s / %r", tgt[0] or "-", tgt[1])
        except (OSError, subprocess.SubprocessError) as e:
            log.info("window docking unavailable: %s", e)

    def _unload(self) -> None:
        q = _qdbus()
        if q:
            subprocess.run([q, "org.kde.KWin", "/Scripting", "org.kde.kwin.Scripting.unloadScript", PLUGIN],
                           capture_output=True, timeout=5)
        if self._script:
            try:
                os.unlink(self._script)
            except OSError:
                pass
            self._script = None

    def stop(self) -> None:
        if self.available:
            self._unload()
        self.target = None
