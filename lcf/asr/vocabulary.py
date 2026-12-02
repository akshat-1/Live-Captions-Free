"""Custom vocabulary: names, product names and jargon the speech model should prefer.

Stored as plain text (one term per line, '#' comments) in ~/.config/lcf/vocabulary.txt, editable
by hand, from the caption bar or with `lcf-ctl vocab`. Applied through sherpa-onnx hotwords
(contextual biasing during beam search): each new utterance picks up the current list, so changes
take effect within seconds and need no model reload.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

MAX_TERMS = 300
MAX_LEN = 60


def default_path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "lcf" / "vocabulary.txt"


def clean(terms) -> list[str]:
    """Trim, drop empty / duplicate (case-insensitive) / over-long entries, keep order."""
    out, seen = [], set()
    for t in terms:
        t = re.sub(r"\s+", " ", str(t).replace("/", " ")).strip()
        if not t or t.startswith("#") or len(t) > MAX_LEN or t.lower() in seen:
            continue
        seen.add(t.lower())
        out.append(t)
    return out[:MAX_TERMS]


def load(path: str | Path | None = None) -> list[str]:
    p = Path(path).expanduser() if path else default_path()
    try:
        return clean(p.read_text(encoding="utf-8").splitlines())
    except OSError:
        return []


def save(terms, path: str | Path | None = None) -> list[str]:
    p = Path(path).expanduser() if path else default_path()
    terms = clean(terms)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("# Live captions: custom words, one per line (names, products, jargon)\n"
                 + "".join(t + "\n" for t in terms), encoding="utf-8")
    return terms


def hotwords(terms) -> str | None:
    """sherpa-onnx hotword string ('a/b/c'). The model writes proper case, but speech gives no
    case information, so each term is also offered in lower case and Capitalised."""
    out, seen = [], set()
    for t in clean(terms):
        for v in (t, t.lower(), t[:1].upper() + t[1:]):
            if v not in seen:
                seen.add(v)
                out.append(v)
    return "/".join(out) if out else None


def ensure_bpe_vocab(model_dir: str | Path) -> Path:
    """sherpa-onnx encodes hotwords with a sentencepiece vocabulary file (piece<TAB>score). The
    exported models ship only tokens.txt (ids in BPE merge order), so build it: score = -id."""
    d = Path(model_dir)
    out = d / "bpe.vocab"
    if out.exists() and out.stat().st_size > 0:
        return out
    lines = []
    for line in (d / "tokens.txt").read_text(encoding="utf-8").splitlines():
        parts = line.rsplit(" ", 1)
        if len(parts) == 2 and parts[1].lstrip("-").isdigit():
            lines.append(f"{parts[0]}\t{-int(parts[1])}")
    try:
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError:                                  # read-only model folder: keep it next to the cache
        out = Path.home() / ".cache" / "lcf" / f"{d.name}-bpe.vocab"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out
