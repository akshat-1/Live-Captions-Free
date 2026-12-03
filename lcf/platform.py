"""Operating-system differences in one place: folders, process checks, memory, helper programs.

Folders follow each system's convention:
  Linux    ~/.config/lcf, ~/.cache/lcf, $XDG_RUNTIME_DIR/lcf   (XDG variables respected)
  Windows  %APPDATA%\\lcf, %LOCALAPPDATA%\\lcf\\cache, %TEMP%\\lcf
  macOS    ~/Library/Application Support/lcf, ~/Library/Caches/lcf, $TMPDIR/lcf
Stdlib only (psutil used when present): the overlay may run on a Python without the engine's deps.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

WINDOWS = sys.platform == "win32"
MACOS = sys.platform == "darwin"
LINUX = sys.platform.startswith("linux")
NAME = "windows" if WINDOWS else "macos" if MACOS else "linux"


def config_dir() -> Path:
    if WINDOWS:
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "lcf"
    if MACOS:
        return Path.home() / "Library" / "Application Support" / "lcf"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "lcf"


def cache_dir() -> Path:
    if WINDOWS:
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "lcf" / "cache"
    if MACOS:
        return Path.home() / "Library" / "Caches" / "lcf"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "lcf"


def data_dir() -> Path:
    if WINDOWS or MACOS:
        return config_dir()
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "lcf"


def runtime_dir() -> Path:
    base = (os.environ.get("XDG_RUNTIME_DIR") if LINUX else None) or tempfile.gettempdir()
    return Path(base) / "lcf"


def models_dir() -> Path:
    env = os.environ.get("LCF_MODELS_DIR")
    return Path(env).expanduser() if env else cache_dir() / "models"


def pid_alive(pid: int) -> bool:
    """Is a process with this id running? (Never signals it: os.kill(pid, 0) would *terminate*
    the process on Windows.)"""
    if pid <= 0:
        return False
    try:
        import psutil
        return psutil.pid_exists(pid)
    except ImportError:
        pass
    if WINDOWS:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259          # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def rss_mb(pid: int | None = None) -> float:
    """Resident memory of a process in MB (0 if unknown)."""
    try:
        import psutil
        return psutil.Process(pid or os.getpid()).memory_info().rss / 2 ** 20
    except Exception:
        pass
    try:
        with open(f"/proc/{pid or 'self'}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def ffmpeg() -> str:
    """ffmpeg on PATH, else the copy bundled with the imageio-ffmpeg package (Windows / macOS
    users rarely have ffmpeg installed)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"                                  # let the OSError name the problem


def python_module_cmd(module: str, *args: str) -> list[str]:
    """Command that runs `python -m module args` with this interpreter (capture helpers)."""
    return [sys.executable, "-u", "-m", module, *args]
