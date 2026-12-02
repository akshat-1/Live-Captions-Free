"""lcf-models: download (and prepare) the local models. Everything runs offline afterwards.

  lcf-models fetch            # ASR (int8 for CPU + fp16 for GPU), diarizer, VAD  (~2 GB on disk)
  lcf-models fetch --cpu-only # only what the CPU path needs (~1.1 GB)
  lcf-models list
"""
from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
NEMOTRON = "csukuangfj2/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms{q}-2026-04-25"
ASSETS = {
    "nemotron-160ms-int8": [(f"{HF}/{NEMOTRON.format(q='-int8')}/resolve/main/{f}", f) for f in
                            ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt",
                             "test_wavs/0.wav", "test_wavs/1.wav", "test_wavs/trans.txt"]],
    "nemotron-160ms-fp32": [(f"{HF}/{NEMOTRON.format(q='')}/resolve/main/{f}", f) for f in
                            ["encoder.onnx", "encoder.data", "decoder.onnx", "joiner.onnx", "tokens.txt"]],
    "sortformer": [(f"{HF}/cgus/diar_streaming_sortformer_4spk-v2.1-onnx/resolve/main/"
                    "diar_streaming_sortformer_4spk-v2.1.onnx", "diar_streaming_sortformer_4spk-v2.1.onnx")],
    # voice fingerprints for naming / recognising speakers (CPU, 0 VRAM)
    "speaker-emb": [(f"https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/{f}", f)
                    for f in ["nemo_en_titanet_small.onnx"]],
    "silero": [("https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
                "silero_vad.onnx")],
}


def fetch(root: Path, names: list[str]) -> None:
    for name in names:
        for url, rel in ASSETS[name]:
            dst = root / name / rel
            if dst.exists() and dst.stat().st_size > 0:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            print(f"downloading {name}/{rel} ...", flush=True)
            tmp = dst.with_suffix(dst.suffix + ".part")
            with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.rename(dst)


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
    sub.add_parser("list")
    a = p.parse_args(argv)

    from lcf.config import load_settings
    root = load_settings().runtime.models_path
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
