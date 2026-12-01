"""lcf-overlay: floating, click-through caption bar (separate process; talks to lcf-daemon).

Runs on the system Python with PySide6 (no engine dependencies). On KDE/wlroots Wayland it is a
layer-shell surface on the *overlay* layer, so it stays above fullscreen video; elsewhere it is a
frameless always-on-top window.

Move it any time by dragging the grip (the dots on its left edge) up or down; double-click the
grip to reset. The rest of the bar is click-through: clicks go to the video underneath.
When the attached feed is an app with a window (KDE), the bar docks to the bottom of that window:
it follows the window when it moves, resizes or goes fullscreen, and the drag sets how high above
the window's bottom edge it sits. Unlocked mode (tray menu, `lcf-ctl overlay unlock`) makes the
whole bar draggable and lets you scroll to change the text size; L or Esc locks it again.
"""
from __future__ import annotations

import html
import itertools
import json
import logging
import os
import sys
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRect, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen, QPixmap, QRegion
from PySide6.QtWebSockets import QWebSocket
from PySide6.QtWidgets import (QApplication, QFileDialog, QInputDialog, QLabel, QMenu,
                               QSystemTrayIcon)

from lcf.overlay.layershell import (ANCHOR_BOTTOM, ANCHOR_LEFT, KBD_NONE, KBD_ON_DEMAND,
                                    LAYER_OVERLAY, LayerShell)
from lcf.overlay.dock import WindowTracker
from lcf.overlay.model import CaptionModel, short_speaker

log = logging.getLogger("lcf.overlay")
CONF = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "lcf" / "overlay.json"


def load_conf() -> dict:
    d = {"font_px": 26, "width_frac": 0.62, "bottom": 90, "left": None, "max_lines": 2,
         "dock_lift": 0.07, "dock": True}
    try:
        d.update(json.loads(CONF.read_text()))
    except (OSError, ValueError):
        pass
    return d


def save_conf(d: dict) -> None:
    try:
        CONF.parent.mkdir(parents=True, exist_ok=True)
        CONF.write_text(json.dumps(d, indent=1))
    except OSError as e:
        log.warning("could not save overlay settings: %s", e)


class Client:
    """Reconnecting WebSocket client for ws://127.0.0.1:PORT/events with request/reply."""

    def __init__(self, url: str, on_event, on_connected) -> None:
        self.url, self.on_event, self.on_connected = url, on_event, on_connected
        self.ws = QWebSocket()
        self.ws.textMessageReceived.connect(self._msg)
        self.ws.connected.connect(lambda: self.on_connected(True))
        self.ws.disconnected.connect(self._lost)
        self._ids = itertools.count(1)
        self._cb: dict[int, object] = {}
        self._retry = QTimer(singleShot=True, interval=2000)
        self._retry.timeout.connect(self.open)

    def open(self) -> None:
        self.ws.open(QUrl(self.url))

    def _lost(self) -> None:
        self.on_connected(False)
        self._cb.clear()
        self._retry.start()

    def _msg(self, raw: str) -> None:
        try:
            m = json.loads(raw)
        except ValueError:
            return
        if m.get("type") == "reply":
            cb = self._cb.pop(m.get("id"), None)
            if cb:
                cb(m)
            return
        self.on_event(m)

    def request(self, op: dict, cb=None) -> None:
        rid = next(self._ids)
        if cb:
            self._cb[rid] = cb
        self.ws.sendTextMessage(json.dumps(dict(op, id=rid)))


class CaptionBar(QLabel):
    """The bar is a single top-level label: KWin effects such as "Rounded Corners" outline
    container windows but leave a bare label alone (checked on this laptop, 2026-12-01)."""

    def __init__(self, conf: dict, model: CaptionModel) -> None:
        super().__init__()
        self.conf, self.model = conf, model
        self.locked = True
        self.layer: LayerShell | None = None
        self._drag: QPoint | None = None
        self.dock_rect = None                  # (x, y, w, h, fullscreen) of the attached app's window
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.label = self
        self.setTextFormat(Qt.RichText)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignLeft | Qt.AlignBottom)
        self._render_timer = QTimer(singleShot=True, interval=30)   # coalesce bursts of events
        self._render_timer.timeout.connect(self.render)
        self._linger = QTimer(interval=1000)                        # fade out old lines
        self._linger.timeout.connect(self.render)
        self._linger.start()
        self._apply_mode(first=True)

    # ---- window placement -----------------------------------------------------------------
    GRIP = 26                                  # px: drag handle on the left edge

    def _screen(self):
        return (self.screen() or QApplication.primaryScreen()).geometry()

    def _geometry(self) -> tuple[int, int, int]:
        """(width, left margin, bottom margin) on the screen."""
        scr = self._screen()
        w = int(scr.width() * self.conf["width_frac"])
        d = self.dock_rect if self.conf.get("dock", True) else None
        if d is not None:
            x, y, dw, dh, _ = d
            w = max(240, min(w, int(dw * 0.94)))
            left = int(x - scr.x() + (dw - w) / 2)
            bottom = int(scr.y() + scr.height() - (y + dh) + self.conf["dock_lift"] * dh)
        else:
            left = self.conf["left"] if self.conf["left"] is not None else (scr.width() - w) // 2
            bottom = self.conf["bottom"]
        left = max(0, min(left, scr.width() - min(w, scr.width())))
        bottom = max(0, min(bottom, scr.height() - max(self.height(), 40)))
        return w, left, bottom

    def place(self) -> None:
        w, left, bottom = self._geometry()
        if w != self.width():
            self.setFixedWidth(w)
            self.setFixedHeight(max(1, self.heightForWidth(w)))
        if self.layer is not None:
            self.layer.set_margins(left=left, bottom=bottom)
        else:
            scr = self._screen()
            self.move(scr.x() + left, scr.y() + scr.height() - bottom - self.height())
        self._update_input()

    def set_dock(self, rect) -> None:
        if rect != self.dock_rect:
            self.dock_rect = rect
            self.place()
            w, left, bottom = self._geometry()
            log.debug("dock %s -> bar width %d, left %d, bottom %d", rect, w, left, bottom)

    def _grip_rect(self) -> QRect:
        return QRect(0, 0, self.GRIP + 6, self.height())

    def _update_input(self) -> None:
        """Locked: only the grip takes the mouse; everything else is click-through."""
        h = self.windowHandle()
        if h is None:
            return
        h.setMask(QRegion(self._grip_rect()) if self.locked else QRegion())

    def _apply_mode(self, first: bool = False) -> None:
        """(Re)create the native window: click-through when locked, interactive when unlocked."""
        visible = self.isVisible()
        if not first:
            self.hide()
        on_wayland = QApplication.platformName() == "wayland"
        flags = Qt.FramelessWindowHint
        if not on_wayland:                  # layer-shell keeps us on top; elsewhere ask the WM
            flags |= Qt.WindowStaysOnTopHint | Qt.Tool
        if self.locked:
            flags |= Qt.WindowDoesNotAcceptFocus   # input limited to the grip by a mask instead
        self.setWindowFlags(flags)
        w, left, bottom = self._geometry()
        self.setFixedWidth(w)
        self.winId()
        self.layer = LayerShell.get(self.windowHandle())
        if self.layer is not None:
            self.layer.set_layer(LAYER_OVERLAY)
            self.layer.set_anchors(ANCHOR_BOTTOM | ANCHOR_LEFT)
            self.layer.set_exclusive_zone(-1)            # don't push other windows away
            self.layer.set_keyboard(KBD_NONE if self.locked else KBD_ON_DEMAND)
            self.layer.set_margins(left=left, bottom=bottom)
        else:                                            # X11 / no layer-shell: move ourselves
            scr = self._screen()
            self.adjustSize()
            self.move(scr.x() + left, scr.y() + scr.height() - bottom - self.height())
        self.render()
        if first or visible:
            self.show()
        self._update_input()

    def set_locked(self, locked: bool) -> None:
        if locked != self.locked:
            self.locked = locked
            self._apply_mode()
            save_conf(self.conf)

    def resize_text(self, step: int) -> None:
        self.conf["font_px"] = max(14, min(64, self.conf["font_px"] + step))
        save_conf(self.conf)
        self.render()

    def _move_by(self, dx: int, dy: int) -> None:
        d = self.dock_rect if self.conf.get("dock", True) else None
        if d is not None:          # docked: up / down = height above the window's bottom edge
            self.conf["dock_lift"] = max(0.0, min(0.85, self.conf["dock_lift"] - dy / max(1.0, d[3])))
        else:
            _, left, bottom = self._geometry()
            self.conf["left"] = left + dx
            self.conf["bottom"] = max(0, bottom - dy)
        self.place()

    # ---- mouse: drag by the grip (always) or anywhere (unlocked) -------------------------------
    def _in_grip(self, pos) -> bool:
        return self._grip_rect().contains(pos.toPoint() if hasattr(pos, "toPoint") else pos)

    def mousePressEvent(self, e) -> None:
        if e.button() == Qt.LeftButton and (not self.locked or self._in_grip(e.position())):
            self._drag = e.globalPosition().toPoint()

    def mouseMoveEvent(self, e) -> None:
        if self._drag is not None:
            p = e.globalPosition().toPoint()
            d = p - self._drag
            self._drag = p
            self._move_by(d.x(), d.y())
        else:
            self.setCursor(Qt.SizeVerCursor if self._in_grip(e.position()) else Qt.ArrowCursor)

    def mouseReleaseEvent(self, e) -> None:
        if self._drag is not None:
            self._drag = None
            save_conf(self.conf)

    def mouseDoubleClickEvent(self, e) -> None:
        if self._in_grip(e.position()):              # reset the position
            self.conf.update(dock_lift=0.07, bottom=90, left=None)
            save_conf(self.conf)
            self.place()

    def wheelEvent(self, e) -> None:
        if not self.locked:
            self.resize_text(2 if e.angleDelta().y() > 0 else -2)

    def keyPressEvent(self, e) -> None:
        if not self.locked and e.key() in (Qt.Key_L, Qt.Key_Escape, Qt.Key_Return):
            self.set_locked(True)

    # ---- drawing -------------------------------------------------------------------------
    def paintEvent(self, e) -> None:
        # background painted here (a stylesheet rgba background comes out far too faint on a
        # translucent top-level window under KWin's blur), then QLabel draws the text
        if getattr(self, "_has_bg", False):
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(12, 12, 14, int(self.conf.get("opacity", 0.78) * 255)))
            r = self.rect().adjusted(1, 1, -1, -1)
            p.drawRoundedRect(r, 12, 12)
            if not self.locked:
                pen = QPen(QColor("#60a5fa"), 2, Qt.DashLine)
                p.setPen(pen); p.setBrush(Qt.NoBrush)
                p.drawRoundedRect(r, 12, 12)
            # grip: two columns of dots on the left edge
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(156, 163, 175, 200))
            cy = self.height() / 2
            for col in (10, 17):
                for k in (-2, -1, 0, 1, 2):
                    p.drawEllipse(QPointF(col, cy + k * 7), 1.8, 1.8)
            p.end()
        super().paintEvent(e)

    def schedule(self) -> None:
        if not self._render_timer.isActive():
            self._render_timer.start()

    def render(self) -> None:
        fp = self.conf["font_px"]
        rows = self.model.rows()
        parts = []
        for r in rows:
            if r.kind == "line":
                pill = (f"<span style='background:{r.color};color:white;font-weight:600;"
                        f"font-size:{int(fp * 0.62)}px'>&nbsp;{html.escape(short_speaker(r.speaker))}&nbsp;</span>")
                parts.append(f"<div style='margin:2px 0'>{pill}&nbsp; {html.escape(r.text)}</div>")
            elif r.kind == "live":
                parts.append(f"<div style='margin:2px 0;color:#c8c8c8'><i>{html.escape(r.text)}</i></div>")
            else:
                who = f"{html.escape(short_speaker(r.speaker))} " if r.speaker else ""
                parts.append(f"<div style='margin:2px 0;color:#9ca3af'>● {who}speaking…</div>")
        show_chip = not self.locked or not self.model.connected or not self.model.feeds
        chip = ""
        if show_chip:
            hint = "  ·  drag to move · scroll = text size · L to lock" if not self.locked else ""
            chip = (f"<div style='color:#9ca3af;font-size:{int(fp * 0.5)}px'>"
                    f"{html.escape(self.model.chip())}{hint}</div>")
        body = chip + "".join(parts)
        self._has_bg = bool(parts or show_chip)
        self.label.setStyleSheet(f"QLabel{{background:transparent;color:white;font-size:{fp}px;"
                                 f"padding:10px 18px 10px {self.GRIP + 10}px;border:none}}")
        self.label.setText(body)
        # word-wrapped labels don't report their height to adjustSize(); size it explicitly
        h = max(1, self.heightForWidth(self.width()))
        if h != self.height():
            self.setFixedHeight(h)
            self.place()                   # keep the bottom edge in place; grip follows the height


def tray_icon() -> QIcon:
    ic = QIcon.fromTheme("media-view-subtitles-symbolic")
    if not ic.isNull():
        return ic
    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.setBrush(QColor("#3b82f6")); p.setPen(Qt.NoPen)
    p.drawRoundedRect(4, 14, 56, 36, 8, 8)
    p.setPen(QColor("white")); p.setFont(QFont("Sans", 18, QFont.Bold))
    p.drawText(pm.rect(), Qt.AlignCenter, "CC")
    p.end()
    return QIcon(pm)


class App:
    def __init__(self, port: int) -> None:
        self.qapp = QApplication.instance() or QApplication(sys.argv)
        self.qapp.setQuitOnLastWindowClosed(False)
        self.qapp.setApplicationName("lcf-overlay")
        self.conf = load_conf()
        self.model = CaptionModel(max_lines=int(self.conf.get("max_lines", 2)))
        self.bar = CaptionBar(self.conf, self.model)
        self.tracker = WindowTracker()
        self.tracker.changed.connect(self.bar.set_dock)
        self.qapp.aboutToQuit.connect(self.tracker.stop)
        self.client = Client(f"ws://127.0.0.1:{port}/events", self.on_event, self.on_connected)
        self.sources: dict = {}
        self.tray = QSystemTrayIcon(tray_icon())
        self.tray.setToolTip("Live captions")
        self.menu = QMenu()
        self.menu.aboutToShow.connect(self.build_menu)
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(lambda r: self.toggle() if r == QSystemTrayIcon.Trigger else None)
        self.tray.show()
        self.build_menu()
        self.client.open()

    # ---- events ------------------------------------------------------------------------------
    def on_connected(self, ok: bool) -> None:
        self.model.connected = ok
        if ok:
            self.refresh_sources()
        self.bar.schedule()

    def on_event(self, m: dict) -> None:
        if m.get("type") == "ui":
            self.ui(m.get("action", "toggle"))
            return
        if self.model.on_event(m):
            self.bar.schedule()
        if m.get("type") == "feeds":                 # dock to the window of the attached app
            remote = [f for f in m.get("feeds", []) if not f.get("local")]
            f = remote[-1] if remote else {}
            self.tracker.follow(f.get("pid"), f.get("app", ""))

    def ui(self, action: str) -> None:
        if action == "toggle":
            self.toggle()
        elif action == "show":
            self.bar.show()
        elif action == "hide":
            self.bar.hide()
        elif action == "lock":
            self.bar.set_locked(True)
        elif action == "unlock":
            self.bar.show(); self.bar.set_locked(False)
        elif action == "bigger":
            self.bar.resize_text(2)
        elif action == "smaller":
            self.bar.resize_text(-2)

    def toggle(self) -> None:
        self.bar.setVisible(not self.bar.isVisible())

    # ---- tray menu --------------------------------------------------------------------------
    def refresh_sources(self) -> None:
        if self.model.connected:
            self.client.request({"op": "list"}, lambda m: self.sources.update(m.get("result") or {}))

    def build_menu(self) -> None:
        self.refresh_sources()                # for next time; uses the cached list now
        m = self.menu
        m.clear()
        if not self.model.connected:
            a = m.addAction("lcf-daemon is not running"); a.setEnabled(False)
        else:
            for f in self.model.feeds:
                a = m.addAction(f"● {f['label'][:60]}" + (" (paused)" if f.get("state") == "paused" else ""))
                a.setEnabled(False)
            att = m.addMenu("Attach / switch to")
            apps = self.sources.get("apps", [])
            for x in apps:
                act = att.addAction(f"{x['label'][:70]}  [{x['state']}]")
                act.triggered.connect(lambda _=False, s=x["serial"]: self.attach({"kind": "app", "target": str(s)}))
            if not apps:
                a = att.addAction("(no app is playing audio)"); a.setEnabled(False)
            att.addSeparator()
            att.addAction("Stream URL…").triggered.connect(self.attach_url)
            att.addAction("File…").triggered.connect(self.attach_file)
            has_mic = any(f.get("local") for f in self.model.feeds)
            mic = m.addAction("Caption my microphone as “You”")
            mic.setCheckable(True); mic.setChecked(has_mic)
            mic.triggered.connect(self.toggle_mic)
            paused = any(f.get("state") == "paused" for f in self.model.feeds)
            m.addAction("Resume" if paused else "Pause").triggered.connect(
                lambda: self.client.request({"op": "resume" if paused else "pause"}))
            m.addAction("Detach all").triggered.connect(lambda: self.client.request({"op": "detach"}))
            ex = m.addMenu("Export this session")
            for fmt, name in (("md", "Markdown"), ("srt", "SubRip .srt"), ("vtt", "WebVTT .vtt")):
                ex.addAction(name).triggered.connect(lambda _=False, f=fmt: self.export(f))
        m.addSeparator()
        m.addAction("Hide captions" if self.bar.isVisible() else "Show captions").triggered.connect(self.toggle)
        m.addAction("Unlock to move / resize" if self.bar.locked else "Lock (click-through)").triggered.connect(
            lambda: self.bar.set_locked(not self.bar.locked))
        m.addAction("Bigger text").triggered.connect(lambda: self.bar.resize_text(2))
        m.addAction("Smaller text").triggered.connect(lambda: self.bar.resize_text(-2))
        m.addSeparator()
        m.addAction("Quit overlay").triggered.connect(self.qapp.quit)

    def _report(self, m: dict) -> None:
        if not m.get("ok"):
            self.tray.showMessage("Live captions", m.get("error", "failed"), QSystemTrayIcon.Warning, 6000)

    def attach(self, req: dict) -> None:
        self.client.request(dict(req, op="attach"), self._report)

    def attach_url(self) -> None:
        url, ok = QInputDialog.getText(None, "Caption a stream", "Stream URL (HLS / RTSP / RTMP / http):")
        if ok and url.strip():
            self.attach({"kind": "url", "url": url.strip()})

    def attach_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(None, "Caption a file (played in real time)")
        if path:
            self.attach({"kind": "file", "path": path})

    def toggle_mic(self, on: bool) -> None:
        if on:
            self.attach({"kind": "mic", "replace": False})
        else:
            for f in self.model.feeds:
                if f.get("local"):
                    self.client.request({"op": "detach", "stream_id": f["stream_id"]})

    def export(self, fmt: str) -> None:
        def done(m: dict) -> None:
            if not m.get("ok"):
                return self._report(m)
            r = m["result"]
            default = str(Path.home() / f"captions-{r['session_id']}.{fmt}")
            path, _ = QFileDialog.getSaveFileName(None, "Save captions", default)
            if path:
                Path(path).write_text(r["text"])
                self.tray.showMessage("Live captions", f"Saved {path}", QSystemTrayIcon.Information, 4000)
        self.client.request({"op": "export", "format": fmt, "session": "current"}, done)

    def run(self) -> int:
        return self.qapp.exec()


def main(argv: list[str] | None = None) -> None:
    import argparse
    p = argparse.ArgumentParser(prog="lcf-overlay", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--unlocked", action="store_true", help="start unlocked (to place the bar)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = App(a.port)
    if a.unlocked:
        app.bar.set_locked(False)
    sys.exit(app.run())


if __name__ == "__main__":
    main()
