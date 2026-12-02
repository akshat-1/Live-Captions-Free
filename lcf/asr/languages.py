"""Caption languages: which are configured (config/models.toml), installed, and how to install one.

Every language maps to a streaming speech model behind the same adapter; installing downloads the
model archive once (then everything runs offline). The chosen language is remembered across
restarts in ~/.config/lcf/state.json.
"""
from __future__ import annotations

import json
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path


def _state_file() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "lcf" / "state.json"


def remembered() -> str | None:
    try:
        return json.loads(_state_file().read_text()).get("language")
    except (OSError, ValueError):
        return None


def remember(code: str) -> None:
    f = _state_file()
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        d = {}
    d["language"] = code
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(d))


def model_dir(settings, code: str) -> Path:
    e = settings.models["asr"][code]
    return settings.runtime.models_path / e["dirs"].get(settings.asr.provider, next(iter(e["dirs"].values())))


def installed(settings, code: str) -> bool:
    d = model_dir(settings, code)
    return d.is_dir() and any(d.glob("encoder*.onnx")) and (d / "tokens.txt").exists()


def listing(settings) -> list[dict]:
    out = []
    for code, e in settings.models.get("asr", {}).items():
        if e.get("hidden"):
            continue
        out.append({"code": code, "name": e.get("name", code), "model": e.get("display_name", ""),
                    "installed": installed(settings, code), "size_mb": e.get("size_mb"),
                    "custom_words": bool(e.get("hotwords")), "current": code == settings.runtime.language})
    return out


def install(settings, code: str, progress=None) -> Path:
    """Download and unpack a language's model archive (no-op if installed)."""
    e = settings.models["asr"][code]
    dst = model_dir(settings, code)
    if installed(settings, code):
        return dst
    url = e.get("archive")
    if not url:
        raise ValueError(f"no download configured for {code!r}; see config/models.toml")
    tmp = dst.with_name(dst.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    arc = tmp / "model.tar.bz2"
    with urllib.request.urlopen(url) as r, open(arc, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if progress and total:
                progress(done / total)
    with tarfile.open(arc, "r:bz2") as t:          # strip the archive's top folder
        for m in t.getmembers():
            parts = Path(m.name).parts[1:]
            if not parts or m.issym() or m.islnk() or ".." in parts:
                continue
            m.name = str(Path(*parts))
            t.extract(m, tmp, filter="data")
    arc.unlink()
    shutil.rmtree(dst, ignore_errors=True)
    tmp.rename(dst)
    return dst
