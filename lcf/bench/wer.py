"""Word error rate of the speech model on a public test set (LibriSpeech test-clean / test-other),
so the numbers can be compared with other systems.

  python -m lcf.bench.wer run --root LibriSpeech/test-clean --shard 0/8 --out shard0.json
  python -m lcf.bench.wer total shard*.json

The model is fed exactly as in live use: streaming, 160 ms chunks, greedy decoding, CPU INT8 model
(set --provider cuda for the FP16 GPU model; --engine / --decoding to compare runners). Each
utterance is decoded on its own (no VAD, no speaker model). Text is normalised with Whisper's
English normaliser when the package `whisper-normalizer` is installed (the convention most published WERs use), else lower case
without punctuation.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path


def simple_norm(s: str) -> str:
    s = s.lower().replace("-", " ")
    return " ".join(re.sub(r"[^a-z0-9' ]", " ", s).split())


def normalizer():
    try:
        from whisper_normalizer.english import EnglishTextNormalizer
        n = EnglishTextNormalizer()
        return "whisper-english", lambda s: " ".join(n(s).split())
    except ImportError:
        return "simple", simple_norm


def edits(ref: list[str], hyp: list[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(hyp) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ref[i - 1] != hyp[j - 1]))
    return d[len(hyp)]


def utterances(root: Path) -> list[tuple[str, Path, str]]:
    """(id, audio path, reference) from LibriSpeech-style `*.trans.txt` files ("ID TEXT" lines)."""
    out = []
    for t in sorted(root.rglob("*trans.txt")):
        for line in t.read_text().splitlines():
            if not line.strip():
                continue
            uid, text = line.split(" ", 1)
            audio = t.parent / (uid if "." in uid else uid + ".flac")
            out.append((uid, audio, text))
    return out


def run(a) -> None:
    import soundfile as sf

    from lcf import cuda_libs
    from lcf.asr.sherpa_transducer import build_from_settings
    from lcf.config import load_settings
    s = load_settings(asr={"provider": a.provider, "num_threads": a.threads, "decoding": a.decoding,
                           "engine": a.engine}, vocabulary={"enabled": False})
    if a.provider == "cuda":
        cuda_libs.preload(s.runtime.cuda_lib_dirs)
    asr = build_from_settings(s)
    norm_name, norm = normalizer()
    i, n = (int(x) for x in a.shard.split("/"))
    utts = utterances(Path(a.root))[i::n]
    if a.limit:
        utts = utts[:a.limit]
    errs = words = 0
    audio_s = dec_s = 0.0
    lines = []
    for uid, path, ref in utts:
        x, sr = sf.read(str(path), dtype="float32", always_2d=False)
        assert sr == 16000, f"{path}: {sr} Hz"
        t0 = time.perf_counter()
        sess = asr.new_session(0.0)
        sess.accept(x)
        sess.decode()
        hyp = " ".join(w.w for w in sess.finish().words)
        dec_s += time.perf_counter() - t0
        audio_s += len(x) / sr
        r, h = norm(ref).split(), norm(hyp).split()
        e = edits(r, h)
        errs += e
        words += len(r)
        lines.append({"id": uid, "ref": ref, "hyp": hyp, "errors": e, "words": len(r)})
    res = {"set": Path(a.root).name, "shard": a.shard, "model": asr.name, "provider": a.provider,
           "engine": type(asr).__name__, "decoding": a.decoding,
           "normalizer": norm_name, "utterances": len(utts), "ref_words": words, "errors": errs,
           "audio_s": round(audio_s, 1), "decode_s": round(dec_s, 1), "threads": a.threads}
    print(json.dumps(res))
    Path(a.out).write_text(json.dumps({**res, "lines": lines}, indent=1))


def total(a) -> None:
    by: dict[str, dict] = {}
    for f in a.files:
        d = json.loads(Path(f).read_text())
        t = by.setdefault(d["set"], {"utterances": 0, "ref_words": 0, "errors": 0, "audio_s": 0.0,
                                     "decode_s": 0.0, "model": d["model"], "normalizer": d["normalizer"],
                                     "provider": d["provider"], "shards": 0})
        for k in ("utterances", "ref_words", "errors", "audio_s", "decode_s"):
            t[k] += d[k]
        t["shards"] += 1
    rows = ["| Test set | Utterances | Words | WER | Speed (× real time, per shard) |", "|---|---|---|---|---|"]
    for name, t in sorted(by.items()):
        t["wer"] = t["errors"] / max(1, t["ref_words"])
        rows.append(f"| LibriSpeech {name} | {t['utterances']} | {t['ref_words']} | **{100 * t['wer']:.2f} %** "
                    f"| {t['audio_s'] / max(1e-9, t['decode_s']):.1f}× |")
    print("\n".join(rows))
    any_t = next(iter(by.values()), {})
    print(f"\nmodel {any_t.get('model')} on {any_t.get('provider')}, streaming 160 ms chunks, greedy; "
          f"normaliser: {any_t.get('normalizer')}")
    if a.json:
        Path(a.json).write_text(json.dumps(by, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m lcf.bench.wer", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--root", required=True, help="e.g. LibriSpeech/test-clean")
    r.add_argument("--shard", default="0/1", help="i/n: every n-th utterance starting at i")
    r.add_argument("--provider", default="cpu", choices=["cpu", "cuda"])
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--engine", default="auto", choices=["auto", "sherpa", "ort"],
                   help="speech model runner: sherpa-onnx or lcf's own ONNX Runtime one (lcf/asr/nemo_ort.py)")
    r.add_argument("--decoding", default="greedy_search", choices=["greedy_search", "modified_beam_search"])
    r.add_argument("--limit", type=int, default=0, help="only the first N utterances of the shard")
    r.add_argument("--out", required=True)
    t = sub.add_parser("total")
    t.add_argument("files", nargs="+")
    t.add_argument("--json", help="also write the totals here")
    a = p.parse_args(argv)
    run(a) if a.cmd == "run" else total(a)


if __name__ == "__main__":
    main()
