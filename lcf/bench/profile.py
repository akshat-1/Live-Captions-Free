"""Per-stage profiler (GPU plan, milestone G1): GPU memory, RAM and speed of each model stage on
each device, measured one stage at a time in its own process so the numbers don't mix.

  python -m lcf.bench.profile                        # all stages, all devices found -> reports/profile.json
  python -m lcf.bench.profile --stages asr:cuda asr:cpu --seconds 60

For each stage: load time, peak GPU memory of the process (nvidia-smi), peak RAM (RSS), and the
real-time factor (processing time / audio time; < 1 = faster than real time) on an excerpt of the
AMI meeting ES2004a fed in the same chunk sizes as the live engine. Changes no behaviour.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

SR = 16000
ROOT = Path(__file__).resolve().parents[2]
AUDIO = ROOT / "testdata" / "ES2004a.Mix-Headset.wav"

# stage name -> (kind, provider, extra settings)
STAGES: dict[str, tuple[str, str, dict]] = {
    "asr:cuda":         ("asr", "cuda", {}),                      # FP16 model on the GPU (engine auto = lcf ORT runner)
    "asr:cuda-sherpa":  ("asr", "cuda", {"engine": "sherpa"}),    # ... through sherpa-onnx (before 2026-12-05)
    "asr:cuda-int8":    ("asr", "cuda", {"int8": True}),          # INT8 model given to the CUDA provider
    "asr:cpu":          ("asr", "cpu", {"threads": 2}),
    "asr:cpu-4t":       ("asr", "cpu", {"threads": 4}),
    "diar:cuda":        ("diar", "cuda", {}),
    "diar:cpu":         ("diar", "cpu", {"threads": 2}),
    "diar:cpu-4t":      ("diar", "cpu", {"threads": 4}),
    "diar:cpu-6t":      ("diar", "cpu", {"threads": 6}),
    "vad:cpu":          ("vad", "cpu", {}),
    "embed:cpu":        ("embed", "cpu", {}),
}


def load_audio(seconds: float, start: float = 245.0) -> np.ndarray:
    import soundfile as sf
    x, sr = sf.read(str(AUDIO), dtype="float32", start=int(start * SR), frames=int(seconds * SR))
    if x.ndim > 1:
        x = x.mean(axis=1)
    assert sr == SR, sr
    return np.ascontiguousarray(x)


def gpu_mem_mb(pid: int) -> float | None:
    """GPU memory used by one process (MB); None if there is no NVIDIA GPU / nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return None
    total = 0.0
    for line in out.strip().splitlines():
        p, mb = [s.strip() for s in line.split(",")]
        if p.isdigit() and int(p) == pid:
            total += float(mb)
    return total


def rss_mb(pid: int) -> float:
    try:
        import psutil
        return psutil.Process(pid).memory_info().rss / 2**20
    except Exception:
        return 0.0


class Sampler:
    """Samples a process's GPU memory and RSS every 0.2 s; keeps the peaks."""

    def __init__(self, pid: int) -> None:
        self.pid, self.gpu, self.rss = pid, 0.0, 0.0
        self.has_gpu = shutil.which("nvidia-smi") is not None
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self.rss = max(self.rss, rss_mb(self.pid))
            if self.has_gpu:
                g = gpu_mem_mb(self.pid)
                if g is not None:
                    self.gpu = max(self.gpu, g)
            self._stop.wait(0.2)

    def stop(self) -> tuple[float | None, float]:
        self._stop.set()
        self._t.join(2)
        self.rss = max(self.rss, rss_mb(self.pid))
        if self.has_gpu:
            g = gpu_mem_mb(self.pid)
            self.gpu = max(self.gpu, g or 0.0)
        return (self.gpu if self.has_gpu else None), self.rss


# ---- the stages (run inside a child process) -------------------------------------------------
def _settings(provider: str, kind: str, extra: dict, config: str | None):
    from lcf.config import load_settings
    over: dict = {}
    if kind == "asr":
        over["asr"] = {"provider": provider, "num_threads": extra.get("threads", 2), "decoding": "greedy_search",
                       "engine": extra.get("engine", "auto")}
    if kind == "diar":
        over["diar"] = {"provider": provider, "num_threads": extra.get("threads", 2)}
    return load_settings(config, **over)


def _run_asr(s, extra: dict, audio: np.ndarray) -> dict:
    from lcf.asr.sherpa_transducer import SherpaTransducerASR, build_from_settings
    if extra.get("int8"):                                      # sherpa, INT8 files, CUDA provider
        entry = s.asr_model_entry()
        asr = SherpaTransducerASR(s.runtime.models_path / entry["dirs"]["cpu"], entry["file_suffix"]["cpu"],
                                  provider="cuda", num_threads=s.asr.num_threads,
                                  model_type=entry.get("model_type", "nemo_transducer"))
    else:
        asr = build_from_settings(s)
    chunk = int(SR * s.asr.chunk_ms / 1000)
    # warm-up (first runs allocate / pick kernels)
    w = asr.new_session(0.0)
    w.accept(audio[: SR * 2]); w.decode(); w.finish()
    sess = asr.new_session(0.0)
    t = time.perf_counter()
    for i in range(0, audio.shape[0], chunk):
        sess.accept(audio[i:i + chunk])
        sess.decode()
    r = sess.finish()
    dt = time.perf_counter() - t
    return {"busy_s": dt, "words": len(r.words), "text_head": " ".join(w.w for w in r.words[:12])}


def _run_diar(s, extra: dict, audio: np.ndarray) -> dict:
    from lcf.diar.sortformer import build_from_settings
    d = build_from_settings(s)
    step = int(SR * 0.08 * s.diar.chunk_len)
    d.feed(audio[: SR * 2]); d.flush(); d.reset()
    t = time.perf_counter()
    n = 0
    for i in range(0, audio.shape[0], step):
        n += len(d.feed(audio[i:i + step], i / SR))
    n += len(d.flush())
    dt = time.perf_counter() - t
    return {"busy_s": dt, "frames_out": n, "provider_in_use": d.provider_in_use,
            "step_ms_p95": float(np.percentile(d.step_ms, 95)) if d.step_ms else None}


def _run_vad(s, extra: dict, audio: np.ndarray) -> dict:
    from lcf.vad.silero import SileroVAD
    v = SileroVAD(str(s.runtime.models_path / s.models["vad"]["silero"]["file"]))
    f = v.frame_samples
    t = time.perf_counter()
    speech = 0
    for i in range(0, audio.shape[0] - f, f):
        speech += v.process(audio[i:i + f], i).is_speech
    return {"busy_s": time.perf_counter() - t, "speech_frac": speech / max(1, audio.shape[0] // f)}


def _run_embed(s, extra: dict, audio: np.ndarray) -> dict:
    from lcf.speakers.embedder import build_from_settings
    e = build_from_settings(s)
    if e is None:
        raise FileNotFoundError("speaker embedding model missing")
    seg = SR * 3                                    # the engine embeds a few seconds of clean speech
    e.embed(audio[:seg])
    t = time.perf_counter()
    k = 0
    for i in range(0, audio.shape[0] - seg, seg):
        e.embed(audio[i:i + seg]); k += 1
    dt = time.perf_counter() - t
    return {"busy_s": dt, "calls": k, "ms_per_call": 1000 * dt / max(1, k)}


RUNNERS = {"asr": _run_asr, "diar": _run_diar, "vad": _run_vad, "embed": _run_embed}


def _child(conn, name: str, seconds: float, config: str | None) -> None:
    try:
        kind, provider, extra = STAGES[name]
        from lcf import cuda_libs
        s = _settings(provider, kind, extra, config)
        if provider == "cuda":
            cuda_libs.preload(s.runtime.cuda_lib_dirs)
        audio = load_audio(seconds)
        conn.send(("phase", "load"))
        t = time.perf_counter()
        out = RUNNERS[kind](s, extra, audio)
        out["total_s"] = time.perf_counter() - t
        out["audio_s"] = audio.shape[0] / SR
        out["rtf"] = out["busy_s"] / out["audio_s"]
        conn.send(("ok", out))
    except Exception as e:  # reported, not raised: one missing device must not stop the profile
        import traceback
        conn.send(("error", f"{type(e).__name__}: {e}\n{traceback.format_exc()[-600:]}"))


def profile_stage(name: str, seconds: float, config: str | None = None) -> dict:
    ctx = mp.get_context("spawn")
    a, b = ctx.Pipe()
    p = ctx.Process(target=_child, args=(b, name, seconds, config), daemon=True)
    p.start()
    smp = Sampler(p.pid)
    res: dict = {"stage": name}
    t0 = time.perf_counter()
    while True:
        if not a.poll(600):
            res["error"] = "timeout"
            break
        kind, payload = a.recv()
        if kind == "phase":
            continue
        if kind == "ok":
            res.update(payload)
        else:
            res["error"] = payload
        break
    gpu, rss = smp.stop()
    p.join(10)
    if p.is_alive():
        p.terminate()
    res["wall_s"] = time.perf_counter() - t0
    res["peak_gpu_mb"] = gpu
    res["peak_rss_mb"] = rss
    return res


def machine() -> dict:
    info = {"python": platform.python_version(), "os": platform.platform(), "cpu_threads": os.cpu_count(),
            "cpu": platform.processor() or platform.machine()}
    try:
        info["cpu"] = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo")
                           if line.startswith("model name"))
    except Exception:
        pass
    if shutil.which("nvidia-smi"):
        try:
            info["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
                                          "--format=csv,noheader"], capture_output=True, text=True,
                                         timeout=5).stdout.strip()
        except Exception:
            pass
    try:
        import onnxruntime as ort
        import sherpa_onnx
        info["onnxruntime"] = ort.__version__
        info["sherpa_onnx"] = sherpa_onnx.__version__
    except Exception:
        pass
    return info


def table(rows: list[dict]) -> str:
    out = ["| stage | peak GPU MB | peak RAM MB | real-time factor | load+run s | note |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            out.append(f"| {r['stage']} | — | — | — | — | error: {r['error'].splitlines()[0][:80]} |")
            continue
        g = "—" if r["peak_gpu_mb"] is None else f"{r['peak_gpu_mb']:.0f}"
        note = r.get("provider_in_use", "") or (f"{r['ms_per_call']:.0f} ms/call" if "ms_per_call" in r else "")
        out.append(f"| {r['stage']} | {g} | {r['peak_rss_mb']:.0f} | {r['rtf']:.3f} | {r['total_s']:.1f} | {note} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="*", default=None, help=f"default: all of {', '.join(STAGES)}")
    ap.add_argument("--seconds", type=float, default=60.0, help="audio length per stage")
    ap.add_argument("--config")
    ap.add_argument("--out", default=str(ROOT / "reports" / "profile.json"))
    a = ap.parse_args(argv)
    names = a.stages or [n for n in STAGES if "cuda" not in n or shutil.which("nvidia-smi")]
    rows = []
    for n in names:
        print(f"profiling {n} ...", flush=True)
        r = profile_stage(n, a.seconds, a.config)
        rows.append(r)
        print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()
                      if k not in ("text_head",)}, flush=True)
    rep = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": machine(), "seconds": a.seconds,
           "audio": f"{AUDIO.name} from 245 s", "stages": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2))
    print()
    print(table(rows))
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
