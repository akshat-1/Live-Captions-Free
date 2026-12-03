"""System-wide shortcuts on Windows (RegisterHotKey), handled inside the overlay's Qt event loop.

  Ctrl+Alt+C  show / hide captions        Ctrl+Alt+P  pause / resume
  Ctrl+Alt+U  lock / unlock (move, resize) Ctrl+Alt+T  transcript

(Linux/KDE: `lcf-ctl install-shortcuts`; macOS: menu-bar icon, or bind `lcf-ctl` in Shortcuts.app.)
A key already taken by another program is skipped with a log line; the others still work.
"""
from __future__ import annotations

import ctypes
import logging
import sys
from ctypes import wintypes

log = logging.getLogger("lcf.overlay")

MOD_ALT, MOD_CONTROL, MOD_NOREPEAT = 0x1, 0x2, 0x4000
WM_HOTKEY = 0x0312
KEYS = {1: ("C", "toggle"), 2: ("P", "pause"), 3: ("U", "unlock"), 4: ("T", "transcript")}


def install(app, on_action) -> object | None:
    """Register the keys; returns the event filter (keep a reference) or None off Windows."""
    if sys.platform != "win32":
        return None
    from PySide6.QtCore import QAbstractNativeEventFilter

    user32 = ctypes.windll.user32
    ok = []
    for hid, (key, action) in KEYS.items():
        if user32.RegisterHotKey(None, hid, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord(key)):
            ok.append(f"Ctrl+Alt+{key}")
        else:
            log.info("Ctrl+Alt+%s is used by another program; not registered", key)

    class Filter(QAbstractNativeEventFilter):
        def nativeEventFilter(self, event_type, message):  # noqa: N802 (Qt name)
            if event_type in (b"windows_generic_MSG", "windows_generic_MSG"):
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == WM_HOTKEY and msg.wParam in KEYS:
                    on_action(KEYS[msg.wParam][1])
                    return True, 0
            return False, 0

    f = Filter()
    app.installNativeEventFilter(f)
    log.info("shortcuts: %s", ", ".join(ok) or "none")
    return f
