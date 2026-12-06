"""Build the release files for every platform from a git revision (default HEAD).

  python scripts/make_release.py               # -> dist/release/
  python scripts/make_release.py --ref v0.2.0

Files (no model weights: setup downloads them, pinned and checksummed, from Hugging Face / GitHub):
  Live-Captions-Free-<v>-linux.tar.gz     source + start.sh
  Live-Captions-Free-<v>-macos.tar.gz     source + start.sh
  Live-Captions-Free-<v>-windows.zip      source + start.bat / start.ps1
  live-captions-free-extension-<browser>-<v>.zip   browser extensions (Firefox, Chrome)
  SHA256SUMS.txt

Only committed files are packed (git archive), so local data, models and personal files can't leak
into a release. Development-only folders (benchmark reports, cluster jobs, CI) are left out.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE = ("reports/", "cluster/", ".github/", "scripts/run_g2b", "scripts/gate_g2b", "scripts/g2b_",
           "scripts/ami_g2b", "scripts/diar_only_g2b")
PLATFORMS = {
    "linux": {"keep": ["start.sh"], "drop": ["start.bat", "start.ps1"], "fmt": "tar.gz"},
    "macos": {"keep": ["start.sh"], "drop": ["start.bat", "start.ps1"], "fmt": "tar.gz"},
    "windows": {"keep": ["start.bat", "start.ps1"], "drop": ["start.sh"], "fmt": "zip"},
}
INSTALL = {
    "linux": """Live-Captions-Free {v} for Linux (x86-64)

1. Requirements: Python 3.11, 3.12 or 3.13 (or uv), PipeWire (default on current distributions),
   ~4 GB free disk space, internet for the first setup only.
   Optional: an NVIDIA GPU (2 GB free memory) - see README "Setup with an NVIDIA GPU".
2. In this folder run:   ./start.sh
   The first run checks the system (lcf-doctor), installs into .venv, downloads the models
   (~1.2 GB for the CPU, ~2 GB with a GPU; resumable, checksummed) and starts captioning.
3. Check the system any time:   .venv/bin/lcf-doctor
""",
    "macos": """Live-Captions-Free {v} for macOS 13+ (Apple Silicon or Intel)

1. Requirements: Python 3.11, 3.12 or 3.13 (brew install python@3.12) or uv, ~3 GB free disk space,
   internet for the first setup only.
2. In Terminal, in this folder:   ./start.sh
   The first run checks the system (lcf-doctor), installs into .venv, downloads the models
   (~1.2 GB; resumable, checksummed) and starts captioning. macOS asks once for
   "Screen & System Audio Recording" permission for Terminal: allow it, then run ./start.sh again.
3. Check the system any time:   .venv/bin/lcf-doctor
""",
    "windows": """Live-Captions-Free {v} for Windows 11 (or Windows 10 build 20348+), x64

1. Requirements: Python 3.11, 3.12 or 3.13 (64-bit) from python.org ("Add python.exe to PATH") or
   "winget install Python.Python.3.12", ~4 GB free disk space, internet for the first setup only.
   Optional: an NVIDIA GPU (2 GB free memory).
2. Double-click start.bat (or run it from a terminal).
   The first run checks the system (lcf-doctor), installs into .venv, downloads the models
   (~1.2 GB for the CPU, ~2 GB with a GPU; resumable, checksummed) and starts captioning.
3. Check the system any time:   .venv\\Scripts\\lcf-doctor.exe
""",
}


def git(*a: str) -> bytes:
    return subprocess.run(["git", *a], cwd=ROOT, check=True, capture_output=True).stdout


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tree(ref: str, dest: Path) -> None:
    """The committed files at ref, minus development-only paths."""
    data = git("archive", "--format=tar", ref)
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        members = [m for m in t.getmembers() if not m.name.startswith(EXCLUDE)]
        t.extractall(dest, members=members, filter="tar")


def pack(src: Path, out: Path, top: str, fmt: str) -> None:
    files = sorted(p for p in src.rglob("*") if p.is_file())
    if fmt == "zip":
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for p in files:
                z.write(p, f"{top}/{p.relative_to(src).as_posix()}")
    else:
        with tarfile.open(out, "w:gz") as t:
            for p in files:
                info = t.gettarinfo(str(p), f"{top}/{p.relative_to(src).as_posix()}")
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with open(p, "rb") as f:
                    t.addfile(info, f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--out", default=str(ROOT / "dist" / "release"))
    a = ap.parse_args()
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "src"
        tree(a.ref, base)
        v = tomllib.loads((base / "pyproject.toml").read_text())["project"]["version"]
        top = f"Live-Captions-Free-{v}"
        made = []
        for name, p in PLATFORMS.items():
            d = Path(tmp) / name
            shutil.copytree(base, d)
            for f in p["drop"]:
                (d / f).unlink(missing_ok=True)
            (d / "INSTALL.txt").write_text(INSTALL[name].format(v=v), newline="\r\n" if name == "windows" else "\n")
            f = out / f"{top}-{name}.{p['fmt']}"
            pack(d, f, top, p["fmt"])
            made.append(f)
        # browser extensions, built from the same revision
        subprocess.run([sys.executable, str(base / "extension" / "build.py")], check=True, capture_output=True)
        for z in sorted((base / "extension" / "dist").glob("live-captions-*.zip")):
            browser = z.stem.split("-")[-1]
            f = out / f"live-captions-free-extension-{browser}-{v}.zip"
            shutil.copy(z, f)
            made.append(f)
    sums = out / "SHA256SUMS.txt"
    sums.write_text("".join(f"{sha256(f)}  {f.name}\n" for f in made))
    for f in made + [sums]:
        print(f"{f.stat().st_size / 1e6:8.2f} MB  {f.name}")


if __name__ == "__main__":
    main()
