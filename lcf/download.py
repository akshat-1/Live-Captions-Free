"""Robust file download (standard library only): retries with back-off, resume, size and SHA-256
checks, progress. Used by `lcf-models` and the language installer.

A file is written to `<dst>.part` and renamed only once it is complete and verified, so an
interrupted download never leaves a broken model behind; the next run resumes the `.part` file.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

CHUNK = 1 << 20
USER_AGENT = "Live-Captions-Free (model setup)"
Progress = Callable[[int, int], None]          # (bytes done, bytes total or 0)


class DownloadError(RuntimeError):
    pass


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def mirror(url: str) -> str:
    """HF_ENDPOINT (the Hugging Face convention) points huggingface.co downloads at a mirror."""
    ep = os.environ.get("HF_ENDPOINT", "").rstrip("/")
    if ep and url.startswith("https://huggingface.co/"):
        return ep + url[len("https://huggingface.co"):]
    return url


def download(url: str, dst: Path, size: int | None = None, sha256: str | None = None,
             progress: Progress | None = None, retries: int = 5, timeout: float = 60.0) -> Path:
    """Download url to dst. Skips the download when dst already exists with the expected size.
    Raises DownloadError after `retries` failed attempts or on a checksum mismatch."""
    dst = Path(dst)
    if dst.exists() and (size is None or dst.stat().st_size == size) and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    url = mirror(url)
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            _fetch(url, part, size, progress, timeout)
            if size is not None and part.stat().st_size != size:
                got = part.stat().st_size
                part.unlink()
                raise DownloadError(f"{dst.name}: got {got} bytes, expected {size}")
            if sha256 and sha256_of(part) != sha256:
                part.unlink()           # corrupt: start over, never resume from it
                raise DownloadError(f"{dst.name}: checksum mismatch (the download was corrupted)")
            part.replace(dst)
            return dst
        except (urllib.error.URLError, OSError, DownloadError, TimeoutError) as e:
            last = e
            if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403, 404):
                break                   # will not get better by retrying
            if attempt < retries:
                wait = min(60, 2 ** attempt)
                print(f"\n  {dst.name}: {e} — retrying in {wait} s ({attempt}/{retries - 1})",
                      file=sys.stderr, flush=True)
                time.sleep(wait)
    raise DownloadError(f"could not download {url}: {last}")


def _fetch(url: str, part: Path, size: int | None, progress: Progress | None, timeout: float) -> None:
    have = part.stat().st_size if part.exists() else 0
    if size is not None and have > size:
        part.unlink()
        have = 0
    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        if have and r.status != 206:        # server ignored the range: start again
            have = 0
        total = size or (int(r.headers.get("Content-Length") or 0) + have)
        with open(part, "ab" if have else "wb") as f:
            done = have
            while chunk := r.read(CHUNK):
                f.write(chunk)
                done += len(chunk)
                if progress:
                    progress(done, total)


def bar(label: str) -> Progress:
    """A one-line terminal progress display: label, percent, MB, speed."""
    t0 = time.monotonic()
    state = {"last": 0.0, "start": None}

    def show(done: int, total: int) -> None:
        now = time.monotonic()
        if state["start"] is None:
            state["start"] = done
        if now - state["last"] < 0.25 and done != total:
            return
        state["last"] = now
        rate = (done - state["start"]) / max(now - t0, 1e-3) / 1e6
        pct = f"{100 * done / total:5.1f}%" if total else "     "
        tot = f"/{total / 1e6:,.0f}" if total else ""
        sys.stdout.write(f"\r  {label:48s} {pct} {done / 1e6:,.0f}{tot} MB  {rate:5.1f} MB/s ")
        if total and done >= total:
            sys.stdout.write("\n")
        sys.stdout.flush()
    return show
