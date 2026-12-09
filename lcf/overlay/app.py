"""lcf-overlay: floating, click-through caption bar (separate process; talks to lcf-daemon).

Runs on the system Python with PySide6 (no engine dependencies). On KDE/wlroots Wayland it is a
layer-shell surface on the *overlay* layer, so it stays above fullscreen video; elsewhere it is a
frameless always-on-top window.

Minimal by design: just the captions, a grip on the left (drag to move it anywhere on the screen,
or onto another screen on X11 / Windows / macOS; double-click to reset) and a "•••" button on the right that opens the
picker: which app to caption (every app playing audio is listed), your microphone as "You", pause,
text size, hide. With nothing attached the whole bar is a "Choose what to caption" button.
Everything else is click-through: clicks go to the video underneath.
The bar is a free-floating window: it stays where you put it, independent of other windows.
Optionally (KDE, "••• > Follow the video window") it follows the attached app's window when that
window moves, resizes or goes fullscreen, keeping the offset you dragged it to; even then it can
be placed anywhere on the screen, inside or outside that window. Unlocked mode (tray menu,
`lcf-ctl overlay unlock`) makes the whole bar draggable and lets you scroll to change the text
size; L or Esc locks it again.
"""
from __future__ import annotations

import html
import itertools
import json
import logging
import os
import sys
import time
from pathlib import Path

from PySide6.QtCore import QPoint, QPointF, QRect, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QGuiApplication, QIcon, QPainter, QPen, QPixmap,
                           QRegion, QTextDocument)
from PySide6.QtWebSockets import QWebSocket
from PySide6.QtWidgets import (QApplication, QFileDialog, QInputDialog, QLabel, QMenu,
                               QSystemTrayIcon, QWidgetAction)

from lcf.overlay.layershell import (ANCHOR_BOTTOM, ANCHOR_LEFT, KBD_NONE, KBD_ON_DEMAND,
                                    LAYER_OVERLAY, LayerShell)
from lcf.overlay.dock import WindowTracker
from lcf.overlay.passthrough import Passthrough
from lcf import platform
from lcf.overlay.model import CaptionModel, short_speaker
from lcf.overlay.transcript import TranscriptPanel

log = logging.getLogger("lcf.overlay")
CONF = platform.config_dir() / "overlay.json"


def load_conf() -> dict:
    d = {"font_px": 26, "width_frac": 0.62, "bottom": 90, "left": None, "max_lines": 2, "screen": None,
         "follow_window": False, "dock_lift": 0.07, "dock_dx": 0.0}
    try:
        saved = json.loads(CONF.read_text())
        if isinstance(saved, dict):
            d.update(saved)
    except (OSError, ValueError):
        pass
    # "dock" (<= 0.2.2) was saved as on by default without anyone choosing it and tied the bar to
    # the captioned app's window; the bar is now free-floating unless "follow_window" is chosen
    d.pop("dock", None)
    return d


def save_conf(d: dict) -> None:
    try:
        CONF.parent.mkdir(parents=True, exist_ok=True)
        CONF.write_text(json.dumps(d, indent=1))
    except OSError as e:
        log.warning("could not save overlay settings: %s", e)


class Client:
    """Reconnecting WebSocket client for ws://127.0.0.1:PORT/events with request/reply."""

    def __init__(self, url: str, on_event, on_connected, port_fn=None) -> None:
        self.url, self.on_event, self.on_connected, self.port_fn = url, on_event, on_connected, port_fn
        self._hello = False
        self.ws = QWebSocket()
        self.ws.textMessageReceived.connect(self._msg)
        self.ws.disconnected.connect(self._lost)
        self._ids = itertools.count(1)
        self._cb: dict[int, object] = {}
        self._retry = QTimer(singleShot=True, interval=2000)
        self._retry.timeout.connect(self.open)

    def open(self) -> None:
        if self.port_fn is not None:                 # re-discover: the daemon may have moved
            self.url = f"ws://127.0.0.1:{self.port_fn()}/events"
        self._hello = False
        self.ws.open(QUrl(self.url))

    def _lost(self) -> None:
        if self._hello:
            self.on_connected(False)
        self._hello = False
        self._cb.clear()
        self._retry.start()

    def _msg(self, raw: str) -> None:
        try:
            m = json.loads(raw)
        except ValueError:
            return
        if not self._hello:                      # only an lcf-daemon counts as connected
            if m.get("type") == "hello" and m.get("schema") == "lcf.v1":
                self._hello = True
                self.on_connected(True)
            else:
                self.ws.close()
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


MENU_STYLE = """
QMenu { background: #141417; color: #e7e7ea; border: 1px solid #2b2b31; border-radius: 12px;
        padding: 6px; font-size: 14px; }
QMenu::item { padding: 7px 18px 7px 12px; border-radius: 7px; margin: 1px 0; }
QMenu::item:selected { background: #2b2b33; }
QMenu::item:disabled { color: #6b6b75; }
QMenu::section { color: #8b8b95; font-size: 11px; padding: 8px 12px 4px; background: transparent; }
QMenu::separator { height: 1px; background: #26262c; margin: 6px 8px; }
QMenu::indicator { width: 16px; height: 16px; margin-left: 4px; }
QMenu::right-arrow { margin-right: 6px; }
"""


def mic_name(label: str) -> str:
    """'Raptor Lake-P/U/H cAVS Digital Microphone' -> 'Digital microphone' (chipset names say
    nothing to people); other names (headsets, USB mics) are kept, shortened."""
    words = label.split()
    if len(words) > 2 and words[-1].lower() == "microphone":
        return f"{words[-2]} microphone"
    return label if len(label) <= 40 else label[:39] + "…"


def captioned_feed(app: dict, feeds: list[dict]) -> dict | None:
    """The attached feed that captures this app's audio stream, if any. A process can play several
    streams (one per browser tab), so streams are matched by serial; the label (process + title)
    is only used for feeds that don't report one (older daemons, other kinds of feed)."""
    for f in feeds:
        if f.get("serial") is not None:
            if f["serial"] == app.get("serial"):
                return f
        elif f.get("label") == app.get("label"):
            return f
    return None


def menu_header(menu: QMenu, text: str) -> None:
    """Small grey heading inside a menu (QMenu sections lose their titles under stylesheets)."""
    lab = QLabel(text)
    lab.setStyleSheet("color:#8b8b95;font-size:11px;font-weight:600;letter-spacing:1px;"
                      "padding:8px 12px 3px;background:transparent")
    act = QWidgetAction(menu)
    act.setDefaultWidget(lab)
    act.setEnabled(False)
    menu.addAction(act)


def styled_menu(parent=None, title: str = "") -> QMenu:
    m = QMenu(title, parent)
    m.setStyleSheet(MENU_STYLE)
    m.setAttribute(Qt.WA_TranslucentBackground)
    m.setWindowFlags(m.windowFlags() | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
    return m


class CaptionBar(QLabel):
    """The bar is a single top-level label: KWin effects such as "Rounded Corners" outline
    container windows but leave a bare label alone (checked on this laptop, 2026-12-01)."""

    menu_requested = Signal(QPoint)            # "•••" clicked (global position for the popup)
    name_requested = Signal(str, str, str)     # speaker pill clicked: stream_id, label, shown name

    def __init__(self, conf: dict, model: CaptionModel) -> None:
        super().__init__()
        self.conf, self.model = conf, model
        self.locked = True
        self.layer: LayerShell | None = None
        # drag: the grabbed point inside the bar, as (x from the left edge, y from the bottom edge).
        # Local coordinates on purpose: a Wayland layer surface doesn't know where it is on the
        # screen, so "global" pointer positions don't follow the bar as it moves
        self._drag: tuple[float, float] | None = None
        self._drag_t = 0.0
        self._off = 0                          # x offset of the compact pill within the full bar
        self._shown = (0, 0)                   # (left, bottom) margins last requested
        self.dock_rect = None                  # (x, y, w, h, fullscreen) of the attached app's window
                                               # (used only when conf["follow_window"] is on)
        self._pills: list[tuple[QRect, object]] = []   # clickable speaker pills -> Row
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WA_MacAlwaysShowToolWindow)       # macOS: stay visible when inactive
        self.passthrough = Passthrough(self)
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
    BTN = 34                                   # px: "•••" button on the right edge

    def _qscreen(self):
        """The screen the bar is on: the one it was last dragged to, if it is still connected."""
        name = self.conf.get("screen")
        if name:
            for s in QGuiApplication.screens():
                if s.name() == name:
                    return s
        return self.screen() or QApplication.primaryScreen()

    def _screen(self):
        return self._qscreen().geometry()

    def _following(self):
        """The attached app's window (x, y, w, h, fullscreen) when the bar follows it, else None."""
        return self.dock_rect if self.conf.get("follow_window") else None

    def _anchor(self, w: int) -> tuple[float, float]:
        """Where the bar sits with no offset: (left, bottom) margins on the screen."""
        scr = self._screen()
        d = self._following()
        if d is not None:                      # centred on the bottom edge of the followed window
            x, y, dw, dh, _ = d
            return x - scr.x() + (dw - w) / 2, scr.y() + scr.height() - (y + dh)
        return (scr.width() - w) / 2, 0.0

    def _clamp(self, w: int, left: float, bottom: float) -> tuple[int, int]:
        """Keep the whole bar on its screen (the only limit: never inside another window's edges)."""
        scr = self._screen()
        left = max(0, min(int(left), scr.width() - min(w, scr.width())))
        bottom = max(0, min(int(bottom), scr.height() - max(self.height(), 40)))
        return left, bottom

    def _width(self) -> int:
        w = int(self._screen().width() * self.conf["width_frac"])
        d = self._following()
        return max(240, min(w, int(d[2] * 0.94))) if d is not None else w

    def _geometry(self) -> tuple[int, int, int]:
        """(width, left margin, bottom margin) on the screen."""
        w = self._width()
        ax, ay = self._anchor(w)
        d = self._following()
        if d is not None:                      # offset from the window, in fractions of its size
            left, bottom = ax + self.conf["dock_dx"] * d[2], ay + self.conf["dock_lift"] * d[3]
        else:
            left = self.conf["left"] if self.conf["left"] is not None else ax
            bottom = self.conf["bottom"]
        return (w, *self._clamp(w, left, bottom))

    def _store(self, w: int, left: int, bottom: int) -> None:
        """Remember a position the user chose, relative to whatever the bar is placed against."""
        d = self._following()
        if d is not None:
            ax, ay = self._anchor(w)
            self.conf["dock_dx"] = (left - ax) / max(1.0, d[2])
            self.conf["dock_lift"] = (bottom - ay) / max(1.0, d[3])
        else:
            self.conf["left"], self.conf["bottom"] = left, bottom

    def place(self) -> None:
        w, left, bottom = self._geometry()
        if self._drag is not None:             # mid-drag: keep the shape, so the bar stays under
            off = self._off                    # the pointer while captions come and go
        else:
            off = 0
            if self._empty():                  # "Choose what to caption": a compact pill
                fm = self.fontMetrics()
                compact = self.GRIP + self.BTN + 40 + int(fm.horizontalAdvance("Choose what to caption ›") * 0.75)
                off = max(0, (w - compact) // 2)
                w = min(w, max(compact, 300))
            elif self._idle:                   # attached, nothing to show (paused video, silence):
                compact = self.GRIP + self.BTN + 26    # just the grip and "•••", no blurred empty strip
                off = max(0, (w - compact) // 2)
                w = compact
            self._off = off
            if w != self.width():
                self.setFixedWidth(w)
        left += off
        self._shown = (left, bottom)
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

    def _btn_rect(self) -> QRect:
        return QRect(self.width() - self.BTN - 6, 0, self.BTN + 6, self.height())

    def _empty(self) -> bool:
        """Nothing to caption yet: the whole bar is a button."""
        return not self.model.feeds

    _idle = False                              # set by render(): a feed is attached, nothing to show

    def _update_input(self) -> None:
        """Locked: only the grip and the button take the mouse; the rest is click-through."""
        h = self.windowHandle()
        if h is None:
            return
        reg = None                                  # None = the whole bar (a small pill here)
        if self.locked and not self._empty() and not self._idle:
            reg = QRegion(self._grip_rect()).united(QRegion(self._btn_rect()))
            for r, _ in self._pills:                   # speaker pills: click to name
                reg = reg.united(QRegion(r))
        if self.passthrough.available:               # Windows / macOS: toggle by mouse position
            self.passthrough.region = reg
            return
        h.setMask(QRegion() if reg is None else reg)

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
        if self.conf.get("screen") and self.windowHandle() is not None:
            self.windowHandle().setScreen(self._qscreen())
        self.layer = LayerShell.get(self.windowHandle())
        if self.layer is not None:
            self.layer.set_screen(self._qscreen())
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
        self.passthrough.window_created()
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
        """Drag: move freely in both directions, anywhere on the screen."""
        w, left, bottom = self._geometry()
        self._store(w, *self._clamp(w, left + dx, bottom - dy))
        self.place()

    def _screen_change(self, global_pos: QPoint) -> bool:
        """The bar was dragged onto another screen: move it there, at the same spot under the
        pointer. Returns True if it changed screens."""
        target = QGuiApplication.screenAt(global_pos)
        cur = self._qscreen()
        if target is None or target is cur:
            return False
        old, new = cur.geometry(), target.geometry()
        w, left, bottom = self._geometry()
        top_left = QPoint(old.x() + left, old.y() + old.height() - bottom - self.height())
        self.conf["screen"] = target.name()
        if self.windowHandle() is not None:
            self.windowHandle().setScreen(target)
        w = self._width()
        nl = top_left.x() - new.x()
        nb = new.y() + new.height() - (top_left.y() + self.height())
        self._store(w, *self._clamp(w, nl, nb))
        if self.layer is not None:             # a layer surface lives on one output: re-create it
            self._apply_mode()
        else:
            self.place()
        return True

    def set_follow(self, on: bool) -> None:
        """Follow the attached app's window (KDE) or stay where the user put the bar."""
        self.conf["follow_window"] = bool(on)
        save_conf(self.conf)
        self.place()

    # ---- mouse: drag by the grip (always) or anywhere (unlocked) -------------------------------
    def _in_grip(self, pos) -> bool:
        return self._grip_rect().contains(pos.toPoint() if hasattr(pos, "toPoint") else pos)

    def _pill_at(self, pos):
        return next((row for r, row in self._pills if r.contains(pos)), None)

    def mousePressEvent(self, e) -> None:
        pos = e.position().toPoint()
        row = self._pill_at(pos)
        if row is not None and e.button() == Qt.LeftButton:
            self.name_requested.emit(row.stream_id, row.label, row.speaker)
        elif e.button() == Qt.LeftButton and self._in_grip(pos):
            self._start_drag(e)
        elif e.button() in (Qt.LeftButton, Qt.RightButton) and (self._btn_rect().contains(pos) or self._empty()
                                                              or self._idle or e.button() == Qt.RightButton):
            r = self._btn_rect()
            self.menu_requested.emit(self.mapToGlobal(QPoint(r.right(), 0)))
        elif e.button() == Qt.LeftButton and not self.locked:
            self._start_drag(e)

    def _start_drag(self, e) -> None:
        p = e.position()
        self._drag = (p.x(), self.height() - p.y())
        self._drag_t = 0.0

    def _drag_to(self, e, final: bool = False) -> None:
        """Move the bar so the grabbed point is under the pointer again."""
        now = time.monotonic()
        if not final and now - self._drag_t < 0.016:     # about one move per screen frame: a
            return                                       # surface move must land before the next
        self._drag_t = now
        gx, gb = self._drag
        p = e.position()
        dx = round(p.x() - gx)                           # pointer right of the grab point: move right
        dy = round(gb - (self.height() - p.y()))         # pointer below it: move down
        if dx or dy:
            self._move_by(dx, dy)

    def mouseMoveEvent(self, e) -> None:
        if self._drag is not None:
            # another screen: only where the window system tells us positions (X11, Windows, macOS)
            if self.layer is not None or not self._screen_change(e.globalPosition().toPoint()):
                self._drag_to(e)
        else:
            pos = e.position().toPoint()
            self.setCursor(Qt.SizeAllCursor if self._in_grip(pos) else
                           Qt.PointingHandCursor if self._btn_rect().contains(pos) or self._empty() or self._idle
                           or self._pill_at(pos) is not None else Qt.ArrowCursor)
            self.setToolTip("Click to name this speaker" if self._pill_at(pos) is not None else "")

    def mouseReleaseEvent(self, e) -> None:
        if self._drag is not None:
            self._drag_to(e, final=True)
            self._drag = None
            save_conf(self.conf)
            self.render()                      # the shape for the current captions again

    def mouseDoubleClickEvent(self, e) -> None:
        if self._in_grip(e.position()):              # reset the position
            self.conf.update(dock_lift=0.07, dock_dx=0.0, bottom=90, left=None)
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
            # grip: two columns of dots on the left edge; "•••" button on the right
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(160, 160, 170, 150))
            cy = self.height() / 2
            for col in (10, 17):
                for k in (-2, -1, 0, 1, 2):
                    p.drawEllipse(QPointF(col, cy + k * 7), 1.6, 1.6)
            if not self._empty():
                bx = self.width() - self.BTN / 2 - 8
                p.setBrush(QColor(255, 255, 255, 34))
                p.drawEllipse(QPointF(bx, cy), 14, 14)
                p.setBrush(QColor(230, 230, 235, 220))
                for k in (-1, 0, 1):
                    p.drawEllipse(QPointF(bx + k * 6, cy), 1.9, 1.9)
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
            if r.kind == "line" and r.label == "SPEAKER_??":    # not sure who spoke: no label at all
                parts.append(f"<div style='margin:2px 0'>{html.escape(r.text)}</div>")
            elif r.kind == "line":
                pill = (f"<span style='background:{r.color};color:white;font-weight:600;"
                        f"font-size:{int(fp * 0.62)}px'>&nbsp;{html.escape(short_speaker(r.speaker))}&nbsp;</span>")
                parts.append(f"<div style='margin:2px 0'>{pill}&nbsp; {html.escape(r.text)}</div>")
            elif r.kind == "live":
                parts.append(f"<div style='margin:2px 0;color:#c8c8c8'><i>{html.escape(r.text)}</i></div>")
            else:
                who = f"{html.escape(short_speaker(r.speaker))} " if r.speaker else ""
                parts.append(f"<div style='margin:2px 0;color:#9ca3af'>● {who}speaking…</div>")
        status = self.model.status_line()
        chip = ""
        if not self.model.connected:
            chip = (f"<div style='color:#a1a1aa;font-size:{int(fp * 0.62)}px'>Captions are off "
                    f"<span style='color:#71717a'>· start lcf-daemon</span></div>")
        elif self._empty():
            chip = (f"<div style='color:#e4e4e7;font-size:{int(fp * 0.68)}px'>Choose what to caption "
                    f"<span style='color:#71717a'>›</span></div>")
        elif status or not self.locked:
            hint = "drag to move · scroll for text size · L to lock" if not self.locked else ""
            text = " · ".join(t for t in (status, hint) if t)
            chip = f"<div style='color:#a1a1aa;font-size:{int(fp * 0.5)}px'>{html.escape(text)}</div>"
        body = chip + "".join(parts)
        self._idle = bool(self.model.connected and not self._empty() and not parts and not chip)
        self._has_bg = bool(parts or chip or self._idle)
        self.label.setStyleSheet(f"QLabel{{background:transparent;color:white;font-size:{fp}px;"
                                 f"padding:10px {self.BTN + 14}px 10px {self.GRIP + 10}px;border:none}}")
        self.label.setText(body)
        self._body, self._row_kinds = body, ([None] if chip else []) + list(rows)
        self.place()                       # width for this state (full bar / pill) first...
        # ...then the height for that width (word-wrapped labels don't report it to adjustSize())
        h = 40 if self._idle else max(1, self.heightForWidth(self.width()))
        if h != self.height():
            self.setFixedHeight(h)
            self.place()                   # keep the bottom edge in place; grip follows the height
        self._locate_pills()
        self._update_input()
        self.update()

    def _locate_pills(self) -> None:
        """Where each line's speaker pill is drawn (same layout as the label's own document)."""
        self._pills = []
        rows = getattr(self, "_row_kinds", [])
        if not any(r is not None and r.kind == "line" and r.label and r.label != "SPEAKER_??" for r in rows):
            return
        fp = self.conf["font_px"]
        pad_l, pad_t = self.GRIP + 10, 10
        doc = QTextDocument()
        f = QFont(self.font()); f.setPixelSize(fp)
        doc.setDefaultFont(f)
        doc.setDocumentMargin(0)
        doc.setTextWidth(max(10, self.width() - pad_l - (self.BTN + 14)))
        doc.setHtml(self._body)
        lay, block, i = doc.documentLayout(), doc.begin(), 0
        pf = QFont(f); pf.setPixelSize(int(fp * 0.62)); pf.setBold(True)
        fm = QFontMetrics(pf)
        while block.isValid() and i < len(rows):
            r = rows[i]
            if r is not None and r.kind == "line" and r.label and r.label != "SPEAKER_??":
                br = lay.blockBoundingRect(block)
                w = fm.horizontalAdvance(f"  {short_speaker(r.speaker)}  ") + 6
                line_h = QFontMetrics(f).height()
                self._pills.append((QRect(pad_l - 4, int(pad_t + br.top()), w + 8, line_h + 4), r))
            block, i = block.next(), i + 1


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
        self.bar.menu_requested.connect(self.show_picker)
        self.bar.name_requested.connect(self.ask_name)
        self.panel = TranscriptPanel()
        self.panel.export_requested.connect(lambda: self.export("md"))
        self.tracker = WindowTracker()
        self.tracker.changed.connect(self.bar.set_dock)
        self.qapp.aboutToQuit.connect(self.tracker.stop)
        from lcf.server import discover
        port_fn = (lambda: port) if port else (lambda: discover.client_port())
        self.client = Client(f"ws://127.0.0.1:{port_fn()}/events", self.on_event, self.on_connected, port_fn)
        self.sources: dict = {}
        self.tray = QSystemTrayIcon(tray_icon())
        self.tray.setToolTip("Live captions")
        self.menu = styled_menu()
        self.menu.aboutToShow.connect(lambda: (self.refresh_sources(), self.build_menu(self.menu)))
        self.tray.setContextMenu(self.menu)
        self.tray.activated.connect(lambda r: self.toggle() if r == QSystemTrayIcon.Trigger else None)
        self.notice_action: dict | None = None       # one-click answer offered by the last notice
        self.tray.messageClicked.connect(self.run_notice_action)
        self.tray.show()
        self.build_menu(self.menu)
        self.picker: QMenu | None = None
        from lcf.overlay import hotkeys
        self._hotkeys = hotkeys.install(self.qapp, self.ui)     # Windows only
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
        if m.get("type") == "notice":
            act = m.get("action")
            text = m.get("text", "")
            if act:
                self.notice_action = act
                text += f"\nClick here (or the tray menu) to: {act.get('label', 'apply')}."
            self.tray.showMessage("Live captions", text, QSystemTrayIcon.Information, 10000 if act else 5000)
            return
        self.panel.on_event(m)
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
        elif action == "pause":                      # toggle every feed
            paused = any(f.get("state") == "paused" for f in self.model.feeds)
            self.client.request({"op": "resume" if paused else "pause"})
        elif action == "bigger":
            self.bar.resize_text(2)
        elif action == "smaller":
            self.bar.resize_text(-2)
        elif action == "transcript":
            self.toggle_transcript()
        elif action == "menu":                       # open the picker (e.g. from a shortcut)
            self.bar.show()
            r = self.bar._btn_rect()
            self.show_picker(self.bar.mapToGlobal(QPoint(r.right(), 0)))

    def toggle(self) -> None:
        self.bar.setVisible(not self.bar.isVisible())

    # ---- tray menu --------------------------------------------------------------------------
    def refresh_sources(self) -> None:
        if self.model.connected:
            self.client.request({"op": "list"}, lambda m: self.sources.update(m.get("result") or {}))

    def show_picker(self, pos: QPoint) -> None:
        """The "•••" button: refresh the list of apps / mics, then pop the menu up at the button."""
        def ready(m: dict | None = None) -> None:
            if m is not None:
                self.sources.update(m.get("result") or {})
            if self.picker is not None:
                self.picker.close()
            self.picker = styled_menu(self.bar)
            self.build_menu(self.picker)
            size = self.picker.sizeHint()
            # Wayland places popups relative to the bar (it doesn't know its own screen position):
            # ask for "just below the button"; near the screen bottom the compositor flips it above
            self.picker.popup(QPoint(pos.x() - size.width(), pos.y() + self.bar.height() + 6))
        if self.model.connected:
            self.client.request({"op": "list"}, ready)
        else:
            ready()

    @staticmethod
    def _short(text: str, n: int = 46) -> str:
        return text if len(text) <= n else text[:n - 1].rstrip() + "…"

    def run_notice_action(self) -> None:
        act, self.notice_action = self.notice_action, None
        if not act or not act.get("op"):
            return
        req = {k: v for k, v in act.items() if k != "label"}

        def done(r: dict) -> None:
            if r.get("error"):
                self.tray.showMessage("Live captions", f"Could not {act.get('label', 'do that').lower()}: "
                                      f"{r['error']}", QSystemTrayIcon.Warning, 8000)
        self.client.request(req, done)

    def build_menu(self, m: QMenu) -> None:
        m.clear()
        if not self.model.connected:
            a = m.addAction("Captions are off — start lcf-daemon"); a.setEnabled(False)
            m.addSeparator()
            m.addAction("Quit").triggered.connect(self.qapp.quit)
            return
        if self.notice_action:
            m.addAction(f"⚠  {self.notice_action.get('label', 'Fix')} for speaker labels").triggered.connect(
                self.run_notice_action)
            m.addSeparator()
        feeds = self.model.feeds
        remote = [f for f in feeds if not f.get("local")]
        mic_feed = next((f for f in feeds if f.get("local")), None)

        menu_header(m, "CAPTION")
        apps = sorted(self.sources.get("apps", []), key=lambda x: (x["state"] != "running", x["label"].lower()))
        for x in apps:
            app = x.get("app") or x["label"].split(":")[0]
            app = app[:1].upper() + app[1:]
            title = x.get("title") or ""
            text = f"{app}  ·  {self._short(title)}" if title else app
            act = m.addAction(text)
            act.setCheckable(True)
            feed = captioned_feed(x, remote)
            act.setChecked(feed is not None)
            if x["state"] != "running":
                act.setToolTip("not playing right now")
            if feed is not None:                   # ticked: a click stops captioning it
                act.triggered.connect(lambda _=False, sid=feed["stream_id"]:
                                      self.client.request({"op": "detach", "stream_id": sid}))
            else:
                act.triggered.connect(lambda _=False, s=x["serial"]: self.attach({"kind": "app", "target": str(s)}))
        if not apps:
            a = m.addAction("No app is playing audio"); a.setEnabled(False)
        shown = [captioned_feed(x, remote) for x in apps]
        for f in remote:                       # attached feeds that aren't apps (file, URL, Chrome tab)
            if not any(s is f for s in shown):
                act = m.addAction(self._short(f["label"].split(": ", 1)[-1], 52))
                act.setCheckable(True); act.setChecked(True)
                act.triggered.connect(lambda _=False, sid=f["stream_id"]:
                                      self.client.request({"op": "detach", "stream_id": sid}))
        more = styled_menu(m, "Other source")
        more.addAction("Stream URL…").triggered.connect(self.attach_url)
        more.addAction("Video or audio file…").triggered.connect(self.attach_file)
        m.addMenu(more)

        m.addSeparator()
        menu_header(m, "MY MICROPHONE  ·  shown as “You”")
        off = m.addAction("Off")
        off.setCheckable(True); off.setChecked(mic_feed is None)
        off.triggered.connect(lambda: self.set_mic(None))
        mics = sorted(self.sources.get("mics", []), key=lambda x: not x.get("default"))
        for x in mics:
            act = m.addAction(mic_name(x["label"]) + ("  (default)" if x.get("default") else ""))
            act.setCheckable(True)
            act.setChecked(mic_feed is not None and (mic_feed.get("mic") == x["name"] or
                                                     (len(mics) == 1 or x.get("default")) and not mic_feed.get("mic")))
            act.triggered.connect(lambda _=False, n=x["name"]: self.set_mic(n))
        speakers = self.model.speakers()
        if speakers:
            m.addSeparator()
            menu_header(m, "SPEAKERS  ·  click to name")
            for sid, label, shown in speakers[:6]:
                nice = short_speaker(label)
                text = f"{shown}" if shown != label else f"{nice}  ·  name…"
                act = m.addAction(text)
                act.triggered.connect(lambda _=False, a=sid, b=label, c=shown: self.ask_name(a, b, c))
        lang = styled_menu(m, "Language")
        lang.aboutToShow.connect(lambda l=lang: self._fill_languages(l))
        m.addMenu(lang)
        m.addAction("Hide transcript" if self.panel.isVisible() else "Transcript…").triggered.connect(
            self.toggle_transcript)
        m.addAction("Custom words…").triggered.connect(self.edit_vocabulary)
        voices = styled_menu(m, "Saved voices")
        voices.aboutToShow.connect(lambda v=voices: self._fill_voices(v))
        m.addMenu(voices)
        m.addSeparator()
        if feeds:
            paused = any(f.get("state") == "paused" for f in feeds)
            m.addAction("Resume" if paused else "Pause").triggered.connect(
                lambda: self.client.request({"op": "resume" if paused else "pause"}))
            m.addAction("Stop captioning").triggered.connect(lambda: self.client.request({"op": "detach"}))
        if self.tracker.available:
            follow = m.addAction("Follow the video window")
            follow.setCheckable(True)
            follow.setChecked(bool(self.conf.get("follow_window")))
            follow.setToolTip("Move the captions with the captioned app's window. Off: they stay where you put them.")
            follow.triggered.connect(lambda on: self.bar.set_follow(on))
        size = styled_menu(m, "Text size")
        size.addAction("Larger").triggered.connect(lambda: self.bar.resize_text(2))
        size.addAction("Smaller").triggered.connect(lambda: self.bar.resize_text(-2))
        m.addMenu(size)
        ex = styled_menu(m, "Save transcript")
        for fmt, name in (("md", "Markdown"), ("srt", "Subtitles (.srt)"), ("vtt", "WebVTT (.vtt)")):
            ex.addAction(name).triggered.connect(lambda _=False, f=fmt: self.export(f))
        m.addMenu(ex)
        m.addAction("Hide captions        Meta+Ctrl+C" if self.bar.isVisible() else "Show captions").triggered.connect(
            self.toggle)
        m.addSeparator()
        m.addAction("Quit").triggered.connect(self.qapp.quit)

    def ask_name(self, stream_id: str, label: str, shown: str) -> None:
        """Click on a speaker pill: who is this? The voice is remembered for next time."""
        nice = short_speaker(label)
        current = shown if shown != label else ""
        name, ok = QInputDialog.getText(None, "Name this speaker",
                                        f"Who is {nice}?  Their voice will be recognised next time.\n"
                                        "(leave empty to go back to “" + nice + "”)", text=current)
        if not ok:
            return
        def done(m: dict) -> None:
            if not m.get("ok"):
                return self._report(m)
            r = m["result"] or {}
            if r.get("name") and not r.get("voice_known"):
                self.tray.showMessage("Live captions", f"{r['name']}: the voice will be saved as soon as "
                                      "they have spoken clearly for a few seconds.", QSystemTrayIcon.Information, 5000)
        self.client.request({"op": "name_speaker", "stream_id": stream_id, "speaker": label,
                             "name": name.strip()}, done)

    def _fill_languages(self, menu: QMenu) -> None:
        def got(m: dict) -> None:
            menu.clear()
            if not m.get("ok"):
                a = menu.addAction(m.get("error", "unavailable")); a.setEnabled(False)
                return
            for x in m["result"]:
                text = x["name"] + ("" if x["installed"] else f"   ·  download {x['size_mb']} MB")
                act = menu.addAction(text)
                act.setCheckable(True); act.setChecked(x["current"])
                act.triggered.connect(lambda _=False, c=x["code"]: self.client.request(
                    {"op": "set_language", "code": c}, self._lang_set))
        menu.clear()
        a = menu.addAction("Loading…"); a.setEnabled(False)
        self.client.request({"op": "languages"}, got)

    def _lang_set(self, m: dict) -> None:
        if not m.get("ok"):
            return self._report(m)
        r = m["result"]
        if r["status"] == "installing":
            self.tray.showMessage("Live captions", f"Downloading the {r['language']} model "
                                  f"({r.get('size_mb')} MB, once). Captions switch when it is ready.",
                                  QSystemTrayIcon.Information, 6000)

    def toggle_transcript(self) -> None:
        """Side panel with the whole session: search, filter by speaker, save."""
        if self.panel.isVisible():
            self.panel.hide_panel()
            return
        self.panel.show_panel()
        if self.model.connected:
            self.client.request({"op": "transcript"},
                                lambda m: self.panel.load(m.get("result") or []) if m.get("ok") else None)

    def edit_vocabulary(self) -> None:
        """Names, products and jargon the captions should spell right (one per line)."""
        def got(m: dict) -> None:
            if not m.get("ok"):
                return self._report(m)
            r = m["result"]
            text, ok = QInputDialog.getMultiLineText(
                None, "Custom words", "Names, products and jargon to recognise — one per line.\n"
                "They apply from the next sentence on.", "\n".join(r["terms"]))
            if ok:
                self.client.request({"op": "set_vocabulary", "terms": text.splitlines()}, self._vocab_saved)
        self.client.request({"op": "vocabulary"}, got)

    def _vocab_saved(self, m: dict) -> None:
        if not m.get("ok"):
            return self._report(m)
        r = m["result"]
        msg = f"{len(r['terms'])} custom words in use." if r["active"] else r["note"]
        self.tray.showMessage("Live captions", msg, QSystemTrayIcon.Information, 4000)

    def _fill_voices(self, menu: QMenu) -> None:
        def got(m: dict) -> None:
            menu.clear()
            voices = (m.get("result") or []) if m.get("ok") else []
            if not voices:
                a = menu.addAction("No saved voices yet" if m.get("ok") else m.get("error", "unavailable"))
                a.setEnabled(False)
                return
            menu_header(menu, "FORGET A VOICE")
            for v in voices:
                act = menu.addAction(v["name"] + ("" if v["voice_known"] else "  (not heard yet)"))
                act.triggered.connect(lambda _=False, pid=v["profile_id"]:
                                      self.client.request({"op": "forget_voice", "profile_id": pid}, self._report))
        menu.clear()
        a = menu.addAction("Loading…"); a.setEnabled(False)
        self.client.request({"op": "voices"}, got)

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

    def set_mic(self, name: str | None) -> None:
        """Caption this microphone as "You" (None = off); replaces a mic already in use."""
        for f in self.model.feeds:
            if f.get("local"):
                self.client.request({"op": "detach", "stream_id": f["stream_id"]})
        if name:
            self.attach({"kind": "mic", "name": name, "replace": False})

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
    p.add_argument("--port", type=int, default=None, help="default: find the running lcf-daemon")
    p.add_argument("--unlocked", action="store_true", help="start unlocked (to place the bar)")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = App(a.port)
    if a.unlocked:
        app.bar.set_locked(False)
    sys.exit(app.run())


if __name__ == "__main__":
    main()
