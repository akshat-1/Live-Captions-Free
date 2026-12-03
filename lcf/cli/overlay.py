"""lcf-overlay launcher. The overlay needs PySide6 (Qt). Windows / macOS: install it into the same
environment (`pip install "lcf[overlay]"`). Linux: the distro's PySide6 matches the desktop's Qt
(Wayland layer-shell), so when the engine venv lacks it, re-run under the system Python with this
checkout on PYTHONPATH (or set LCF_OVERLAY_PYTHON)."""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
from pathlib import Path


def main() -> None:
    if importlib.util.find_spec("PySide6") is not None:
        from lcf.overlay.app import main as run
        return run()
    py = os.environ.get("LCF_OVERLAY_PYTHON")
    if not py and sys.platform == "linux":            # distro PySide6 (matches the system Qt / KDE)
        py = shutil.which("python3", path="/usr/bin:/usr/local/bin")
    if not py:
        raise SystemExit("lcf-overlay needs PySide6: `pip install \"lcf[overlay]\"` "
                         "(on Linux the distro package also works, e.g. `pacman -S pyside6`)")
    root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if os.name == "nt":                               # no exec on Windows: run and pass the exit code on
        import subprocess
        raise SystemExit(subprocess.call([py, "-m", "lcf.overlay", *sys.argv[1:]], env=env))
    os.execve(py, [py, "-m", "lcf.overlay", *sys.argv[1:]], env)


if __name__ == "__main__":
    main()
