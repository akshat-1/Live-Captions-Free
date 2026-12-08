"""Put a Qt window on the Wayland layer-shell "overlay" layer via KDE's LayerShellQt (ctypes).

LayerShellQt has no Python bindings, but its API is a handful of C++ methods with plain int / small
struct arguments, which ctypes can call directly (Itanium C++ ABI on Linux). If the library or the
protocol is missing (X11, GNOME without layer-shell...) `LayerShell.get()` returns None and the
caller falls back to a normal frameless always-on-top window.
"""
from __future__ import annotations

import ctypes
import logging

log = logging.getLogger(__name__)

ANCHOR_TOP, ANCHOR_BOTTOM, ANCHOR_LEFT, ANCHOR_RIGHT = 1, 2, 4, 8
LAYER_TOP, LAYER_OVERLAY = 2, 3
KBD_NONE, KBD_EXCLUSIVE, KBD_ON_DEMAND = 0, 1, 2

_SYMS = {
    "get": "_ZN12LayerShellQt6Window3getEP7QWindow",
    "layer": "_ZN12LayerShellQt6Window8setLayerENS0_5LayerE",
    "anchors": "_ZN12LayerShellQt6Window10setAnchorsE6QFlagsINS0_6AnchorEE",
    "kbd": "_ZN12LayerShellQt6Window24setKeyboardInteractivityENS0_21KeyboardInteractivityE",
    "zone": "_ZN12LayerShellQt6Window16setExclusiveZoneEi",
    "margins": "_ZN12LayerShellQt6Window10setMarginsERK8QMargins",
    "screen": "_ZN12LayerShellQt6Window9setScreenEP7QScreen",          # LayerShellQt 6.x; optional
}


class _QMargins(ctypes.Structure):
    _fields_ = [("left", ctypes.c_int), ("top", ctypes.c_int), ("right", ctypes.c_int),
                ("bottom", ctypes.c_int)]


class LayerShell:
    def __init__(self, lib, ptr: int) -> None:
        self._lib, self._p = lib, ptr

    @classmethod
    def get(cls, qwindow) -> "LayerShell | None":
        """Call before the window is shown. Returns None when layer-shell is unavailable."""
        from PySide6.QtGui import QGuiApplication
        if QGuiApplication.platformName() != "wayland":
            return None
        try:
            import shiboken6
            lib = ctypes.CDLL("libLayerShellQtInterface.so.6")
            f = getattr(lib, _SYMS["get"])
            f.restype, f.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
            for k, args in (("layer", [ctypes.c_int]), ("anchors", [ctypes.c_int]), ("kbd", [ctypes.c_int]),
                            ("zone", [ctypes.c_int]), ("margins", [ctypes.POINTER(_QMargins)])):
                m = getattr(lib, _SYMS[k])
                m.restype, m.argtypes = None, [ctypes.c_void_p, *args]
            try:
                m = getattr(lib, _SYMS["screen"])
                m.restype, m.argtypes = None, [ctypes.c_void_p, ctypes.c_void_p]
            except AttributeError:
                pass                                  # older LayerShellQt: the compositor picks
            ptr = f(shiboken6.getCppPointer(qwindow)[0])
        except (OSError, AttributeError) as e:
            log.info("layer-shell unavailable (%s); using a normal always-on-top window", e)
            return None
        return cls(lib, ptr) if ptr else None

    def _call(self, k: str, *a) -> None:
        getattr(self._lib, _SYMS[k])(self._p, *a)

    def set_layer(self, layer: int) -> None:
        self._call("layer", layer)

    def set_anchors(self, anchors: int) -> None:
        self._call("anchors", anchors)

    def set_keyboard(self, mode: int) -> None:
        self._call("kbd", mode)

    def set_exclusive_zone(self, z: int) -> None:
        self._call("zone", z)

    def set_screen(self, qscreen) -> None:
        """Put the surface on this screen (before it is shown). No-op on older LayerShellQt."""
        if qscreen is None or not hasattr(self._lib, _SYMS["screen"]):
            return
        import shiboken6
        self._call("screen", shiboken6.getCppPointer(qscreen)[0])

    def set_margins(self, left: int = 0, top: int = 0, right: int = 0, bottom: int = 0) -> None:
        m = _QMargins(left, top, right, bottom)
        self._call("margins", ctypes.byref(m))
