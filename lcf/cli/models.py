"""lcf-models: download (and prepare) the local models. Everything runs offline afterwards.

  lcf-models fetch            # ASR (int8 for CPU + fp16 for GPU), diarizer, VAD  (~2 GB on disk)
  lcf-models fetch --cpu-only # only what the CPU path needs (~1.1 GB)
  lcf-models list
  lcf-models verify           # check every installed file against its pinned SHA-256
  lcf-models languages        # caption languages, installed or not
  lcf-models fetch --lang de  # install another language's speech model
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from lcf.download import DownloadError, bar, download, sha256_of

MANIFEST = Path(__file__).resolve().parent.parent / "models_manifest.json"
GB = 1e9


def manifest() -> dict:
    """{name: [{url, path, size, sha256}]}: pinned revisions, checked after every download."""
    return json.loads(MANIFEST.read_text())["assets"]


ASSETS = {k: [(f["url"], f["path"]) for f in v] for k, v in manifest().items()}


def missing(root: Path, names: list[str]) -> list[tuple[str, dict]]:
    m = manifest()
    return [(n, f) for n in names for f in m[n]
            if not ((root / n / f["path"]).exists() and (root / n / f["path"]).stat().st_size == f["size"])]


def fetch(root: Path, names: list[str]) -> None:
    todo = missing(root, names)
    if not todo:
        return
    need = sum(f["size"] for _, f in todo)
    if "nemotron-160ms-fp32" in names:
        need += 1.3 * GB                    # the fp16 copy is written next to the fp32 one
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    if free < need * 1.05:
        raise SystemExit(f"not enough disk space in {root}: {need / GB:.1f} GB needed, {free / GB:.1f} GB free. "
                         "Free some space, or set LCF_MODELS_DIR to a bigger drive.")
    print(f"downloading {len(todo)} file(s), {sum(f['size'] for _, f in todo) / GB:.2f} GB, into {root}",
          flush=True)
    for name, f in todo:
        try:
            download(f["url"], root / name / f["path"], f["size"], f["sha256"], bar(f"{name}/{f['path']}"))
        except DownloadError as e:
            raise SystemExit(f"error: {e}\nCheck the internet connection (or a proxy: HTTPS_PROXY; a "
                             "Hugging Face mirror: HF_ENDPOINT) and run the same command again; finished "
                             "files are kept and a partial one resumes.") from None


def verify(root: Path, names: list[str] | None = None, full: bool = True) -> list[str]:
    """Problems with the installed models (empty: all good). full: check every SHA-256."""
    problems = []
    for name, files in manifest().items():
        if names is not None and name not in names:
            continue
        if not (root / name).exists():
            continue
        for f in files:
            p = root / name / f["path"]
            if not p.exists():
                problems.append(f"{name}/{f['path']}: missing")
            elif p.stat().st_size != f["size"]:
                problems.append(f"{name}/{f['path']}: wrong size")
            elif full and sha256_of(p) != f["sha256"]:
                problems.append(f"{name}/{f['path']}: checksum mismatch")
    return problems


def make_fp16(root: Path, keep_fp32: bool) -> None:
    from lcf.tools.fp16 import convert
    src, dst = root / "nemotron-160ms-fp32", root / "nemotron-160ms-fp16"
    for part in ("encoder", "decoder", "joiner"):
        if not (dst / f"{part}.onnx").exists():
            print(f"converting {part} to fp16 ...", flush=True)
            convert(str(src / f"{part}.onnx"), str(dst / f"{part}.onnx"))
    shutil.copy(src / "tokens.txt", dst / "tokens.txt")
    if not keep_fp32:
        shutil.rmtree(src)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lcf-models", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--cpu-only", action="store_true")
    f.add_argument("--keep-fp32", action="store_true", help="keep the 2.4 GB fp32 ASR after conversion")
    f.add_argument("--lang", help="also install the speech model for this language (see `languages`)")
    sub.add_parser("list")
    sub.add_parser("verify", help="check installed models against their pinned checksums")
    sub.add_parser("languages", help="caption languages and whether they are installed")
    a = p.parse_args(argv)

    from lcf.config import load_settings
    settings = load_settings()
    root = settings.runtime.models_path
    if a.cmd == "languages":
        from lcf.asr import languages as L
        for x in L.listing(settings):
            mark = "installed" if x["installed"] else f"not installed ({x['size_mb']} MB)"
            print(f"{x['code']:4s} {x['name']:18s} {mark:28s} {x['model']}")
        return
    if a.cmd == "fetch" and a.lang:
        from lcf.asr import languages as L
        if a.lang not in settings.models.get("asr", {}):
            raise SystemExit(f"unknown language {a.lang!r}; see `lcf-models languages`")
        print(f"installing {a.lang} ...", flush=True)
        L.install(settings, a.lang, lambda f: print(f"\r  {100 * f:5.1f}%", end="", flush=True))
        print("\n", a.lang, "ready")
        return
    if a.cmd == "verify":
        bad = verify(root)
        for b in bad:
            print("  problem:", b)
        print("models OK" if not bad else f"{len(bad)} problem(s): run `lcf-models fetch` to repair")
        sys.exit(1 if bad else 0)
    if a.cmd == "list":
        for d in sorted(root.glob("*")):
            size = sum(x.stat().st_size for x in d.rglob("*") if x.is_file()) / 1e6
            print(f"{d.name:28s} {size:8.0f} MB")
        return
    names = ["nemotron-160ms-int8", "sortformer", "silero", "speaker-emb"]
    if not a.cpu_only and not (root / "nemotron-160ms-fp16" / "encoder.onnx").exists():
        names.append("nemotron-160ms-fp32")
    fetch(root, names)
    if "nemotron-160ms-fp32" in names:
        make_fp16(root, a.keep_fp32)
    print("models ready in", root)


if __name__ == "__main__":
    main()
