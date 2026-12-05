"""Transcript panel: the session so far, searchable and filterable by speaker.

A side panel down the right edge of the screen (Wayland layer-shell, top layer: above normal
windows, below the caption bar; takes the keyboard only when you click into it), or a normal window
elsewhere. Lines update live; search highlights matches; the speaker filter shows one person.
Opening it loads the whole session from the daemon, so nothing said before is missing.
"""
from __future__ import annotations

import html
import re

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QTextBrowser,
                               QVBoxLayout, QWidget)

from lcf.names import NameHistory
from lcf.overlay.layershell import (ANCHOR_BOTTOM, ANCHOR_RIGHT, ANCHOR_TOP, KBD_ON_DEMAND, LAYER_TOP,
                                    LayerShell)
from lcf.overlay.model import short_speaker, speaker_color

STYLE = """
QWidget#panel { background: transparent; }
QLineEdit, QComboBox { background: #1c1c21; color: #e7e7ea; border: 1px solid #2d2d34; border-radius: 8px;
                       padding: 6px 10px; font-size: 13px; }
QComboBox::drop-down { border: 0; width: 18px; }
QComboBox QAbstractItemView { background: #1c1c21; color: #e7e7ea; selection-background-color: #2b2b33; }
QTextBrowser { background: transparent; color: #e7e7ea; border: 0; font-size: 14px; }
QPushButton { background: transparent; color: #a1a1aa; border: 0; font-size: 18px; padding: 2px 8px; }
QPushButton:hover { color: #ffffff; }
QLabel#title { color: #e7e7ea; font-size: 14px; font-weight: 600; }
QLabel#count { color: #71717a; font-size: 12px; }
"""


def fmt_time(t: float) -> str:
    t = max(0, int(t))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


class TranscriptPanel(QWidget):
    closed = Signal()
    export_requested = Signal()

    WIDTH = 430

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("panel")
        self.setStyleSheet(STYLE)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setWindowTitle("Transcript — Live captions")
        self.segs: dict[str, dict] = {}            # seg_id -> {stream, label, text, t0}
        self.names = NameHistory()                     # names by line start (lcf.names)
        self._follow = True
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 12, 14)
        lay.setSpacing(10)
        top = QHBoxLayout()
        title = QLabel("Transcript"); title.setObjectName("title")
        self.count = QLabel(""); self.count.setObjectName("count")
        save = QPushButton("⤓"); save.setToolTip("Save transcript"); save.clicked.connect(self.export_requested)
        close = QPushButton("×"); close.setToolTip("Close"); close.clicked.connect(self.hide_panel)
        top.addWidget(title); top.addWidget(self.count); top.addStretch(1); top.addWidget(save); top.addWidget(close)
        lay.addLayout(top)
        row = QHBoxLayout()
        self.search = QLineEdit(); self.search.setPlaceholderText("Search…"); self.search.setClearButtonEnabled(True)
        self.who = QComboBox(); self.who.addItem("Everyone", None)
        row.addWidget(self.search, 3); row.addWidget(self.who, 2)
        lay.addLayout(row)
        self.view = QTextBrowser(); self.view.setOpenLinks(False)
        lay.addWidget(self.view, 1)
        self.search.textChanged.connect(lambda _: self.schedule(force_follow=False))
        self.who.currentIndexChanged.connect(lambda _: self.schedule(force_follow=False))
        self.view.verticalScrollBar().valueChanged.connect(self._scrolled)
        self._timer = QTimer(singleShot=True, interval=250)
        self._timer.timeout.connect(self.render)
        self.layer: LayerShell | None = None
        self._made = False

    # ---- window -------------------------------------------------------------------------------
    def show_panel(self) -> None:
        if not self._made:
            self.resize(self.WIDTH, 700)
            self.winId()
            self.layer = LayerShell.get(self.windowHandle())
            if self.layer is not None:                 # a real side panel on the right edge
                self.layer.set_layer(LAYER_TOP)
                self.layer.set_anchors(ANCHOR_TOP | ANCHOR_BOTTOM | ANCHOR_RIGHT)
                self.layer.set_keyboard(KBD_ON_DEMAND)
                self.layer.set_exclusive_zone(0)
                self.layer.set_margins(top=40, bottom=40, right=12)
                self.setFixedWidth(self.WIDTH)
            self._made = True
        self.render()
        self.show()

    def hide_panel(self) -> None:
        self.hide()
        self.closed.emit()

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(16, 16, 19, 236))
        p.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 14, 14)
        p.end()

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key_Escape:
            if self.search.text():
                self.search.clear()
            else:
                self.hide_panel()
        else:
            super().keyPressEvent(e)

    # ---- data -----------------------------------------------------------------------------------
    def load(self, rows: list[dict]) -> None:
        """Backfill from the daemon (whole session so far)."""
        for r in rows:
            self.segs.setdefault(r["seg_id"], {"stream": r["stream_id"], "label": r["speaker"],
                                               "text": r["text"], "t0": r["t0"], "name": r.get("name")})
        self.schedule()

    def on_event(self, ev: dict) -> None:
        t = ev.get("type")
        if t == "commit":
            self.segs[ev["seg_id"]] = {"stream": ev.get("stream_id", ""), "label": ev["speaker"],
                                       "text": ev["text"], "t0": ev.get("t0", 0.0)}
            if len(self.segs) > 5000:                  # bounded for very long sessions
                for k in list(self.segs)[:1000]:
                    self.segs.pop(k)
        elif t == "relabel":
            for sid in ev.get("seg_ids", []):
                if sid in self.segs:
                    self.segs[sid]["label"] = ev["new_speaker"]
        elif t == "names":
            self.names.apply(ev.get("stream_id", ""), {k: v["name"] for k, v in (ev.get("names") or {}).items()},
                             ev.get("valid_from"))
        else:
            return
        if self.isVisible():
            self.schedule()

    def _shown(self, stream: str, label: str, t0: float | None = None, loaded: str | None = None) -> str:
        found, name = self.names.lookup(stream, label, t0)
        return (name if found else loaded) or short_speaker(label)

    def _scrolled(self, v: int) -> None:
        sb = self.view.verticalScrollBar()
        self._follow = v >= sb.maximum() - 4           # at the bottom: keep following new lines

    def schedule(self, force_follow: bool | None = None) -> None:
        if not self._timer.isActive():
            self._timer.start()

    # ---- drawing --------------------------------------------------------------------------------
    def _speaker_options(self) -> None:
        current = self.who.currentData()
        people = {}
        for s in self.segs.values():
            if s["label"].startswith("SPEAKER_") or s["label"] == "You":
                n = self._shown(s["stream"], s["label"], s["t0"], s.get("name"))
                people[(s["stream"], s["label"], n)] = n
        items = sorted(set(people.values()), key=str.lower)
        have = [self.who.itemText(i) for i in range(1, self.who.count())]
        if have != items:
            self.who.blockSignals(True)
            self.who.clear()
            self.who.addItem("Everyone", None)
            for n in items:
                self.who.addItem(n, n)
            i = self.who.findData(current)
            self.who.setCurrentIndex(i if i >= 0 else 0)
            self.who.blockSignals(False)

    def render(self) -> None:
        if not self.isVisible() and self._made:
            return
        self._speaker_options()
        q = self.search.text().strip()
        who = self.who.currentData()
        rx = re.compile(re.escape(q), re.I) if q else None
        parts, shown, prev = [], 0, None
        for s in sorted(self.segs.values(), key=lambda s: s["t0"]):
            name = self._shown(s["stream"], s["label"], s["t0"], s.get("name"))
            if who and name != who:
                continue
            if rx and not rx.search(s["text"]) and not rx.search(name):
                continue
            shown += 1
            text = html.escape(s["text"])
            if rx:
                text = rx.sub(lambda m: f"<span style='background:#854d0e;color:#fff'>{m.group(0)}</span>", text)
            head = ""
            if (s["stream"], s["label"]) != prev or rx or who:
                color = speaker_color(s["label"])
                head = (f"<div style='margin-top:10px'><span style='color:{color};font-weight:600'>"
                        f"{html.escape(name)}</span>&nbsp;&nbsp;<span style='color:#71717a;font-size:11px'>"
                        f"{fmt_time(s['t0'])}</span></div>")
            parts.append(f"{head}<div style='margin:2px 0 0 0;line-height:140%'>{text}</div>")
            prev = (s["stream"], s["label"])
        if not parts:
            parts = ["<div style='color:#71717a;margin-top:20px'>"
                     + ("No matching lines." if (q or who) else "Captions will appear here.") + "</div>"]
        total = len(self.segs)
        self.count.setText(f"{shown} of {total} lines" if (q or who) else f"{total} lines")
        sb = self.view.verticalScrollBar()
        keep = sb.value()
        self.view.setHtml("".join(parts))
        if self._follow and not (q or who):
            sb.setValue(sb.maximum())
        else:
            sb.setValue(min(keep, sb.maximum()))
