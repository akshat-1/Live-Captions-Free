"""Click-through for the caption bar on Windows and macOS.

On Wayland the bar gives the compositor an input region (only the grip, the button and the speaker
pills take the mouse). Windows and macOS have no input-only region: a window mask also cuts what is
drawn. Instead, every 40 ms we look where the mouse is: over an interactive part the window takes
clicks, anywhere else the whole window ignores the mouse (clicks go to the video / call below).

  Windows  WS_EX_TRANSPARENT on the (already layered) window
  macOS    NSWindow.ignoresMouseEvents; also keeps the bar on all Spaces and over fullscreen apps
"""
from __future__ import annotations

import ctypes
import logging
import sys

log = logging.getLogger("lcf.overlay")

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000


def ex_style(style: int, ignore: bool) -> int:
    style |= WS_EX_LAYERED | WS_EX_TOOLWINDOW
    return (style | WS_EX_TRANSPARENT) if ignore else (style & ~WS_EX_TRANSPARENT)


NATIVE = {"win32": "windows", "darwin": "cocoa"}      # Qt platform that gives real native windows


class Passthrough:
    def __init__(self, widget) -> None:
        from PySide6.QtCore import QTimer
        from PySide6.QtGui import QGuiApplication
        # only with the real native window: under e.g. Qt's "offscreen" platform the window id is
        # not an HWND / NSView, and treating it as one crashes the process
        self.available = NATIVE.get(sys.platform) == QGuiApplication.platformName()
        self.w = widget
        self.region = None                  # QRegion of interactive parts; None = whole window
        self._ignoring: bool | None = None
        self._timer = QTimer(widget, interval=40)
        self._timer.timeout.connect(self.tick)
        if self.available:
            self._timer.start()

    def window_created(self) -> None:
        """Call after the native window exists (and after window flags change)."""
        self._ignoring = None
        if not self.available:
            return
        if sys.platform == "darwin":
            try:
                win = self._nswindow()
                # canJoinAllSpaces | stationary | fullScreenAuxiliary: visible over fullscreen apps
                win.setCollectionBehavior_((1 << 0) | (1 << 4) | (1 << 8))
                win.setLevel_(25)                       # NSStatusWindowLevel
                win.setHidesOnDeactivate_(False)
            except Exception as e:
                log.info("macOS window setup failed: %s", e)
        self.tick()

    def tick(self) -> None:
        from PySide6.QtGui import QCursor
        if not self.w.isVisible():
            return
        if self.region is None:
            ignore = False
        else:
            pos = self.w.mapFromGlobal(QCursor.pos())
            ignore = not self.region.contains(pos)
        if ignore != self._ignoring:
            self._set(ignore)
            self._ignoring = ignore

    def _nswindow(self):
        import objc
        view = objc.objc_object(c_void_p=ctypes.c_void_p(int(self.w.winId())))
        return view.window()

    def _set(self, ignore: bool) -> None:
        if not self.available:
            return
        try:
            if sys.platform == "win32":
                u = ctypes.windll.user32
                get = getattr(u, "GetWindowLongPtrW", u.GetWindowLongW)
                put = getattr(u, "SetWindowLongPtrW", u.SetWindowLongW)
                get.restype = put.restype = ctypes.c_ssize_t
                get.argtypes = [ctypes.c_void_p, ctypes.c_int]
                put.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
                hwnd = ctypes.c_void_p(int(self.w.winId()))
                put(hwnd, GWL_EXSTYLE, ex_style(get(hwnd, GWL_EXSTYLE), ignore))
            elif sys.platform == "darwin":
                self._nswindow().setIgnoresMouseEvents_(ignore)
        except Exception as e:                      # never break the overlay over this
            log.debug("click-through toggle failed: %s", e)
