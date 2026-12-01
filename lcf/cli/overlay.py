"""lcf-overlay launcher: the overlay needs PySide6 (Qt), which lives in the system Python, not in
the engine venv. Re-run it there with this checkout on PYTHONPATH."""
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
    py = os.environ.get("LCF_OVERLAY_PYTHON") or shutil.which("python3", path="/usr/bin:/usr/local/bin")
    if not py:
        raise SystemExit("lcf-overlay needs Python with PySide6 (e.g. `pacman -S pyside6`)")
    root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ, PYTHONPATH=root + os.pathsep + os.environ.get("PYTHONPATH", ""))
    os.execve(py, [py, "-m", "lcf.overlay", *sys.argv[1:]], env)


if __name__ == "__main__":
    main()
