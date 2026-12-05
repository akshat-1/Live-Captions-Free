"""Milestone G2b experiments, diarizer only (no speech model): speed and frame accuracy on ES2004a.

Speed: per-step time (p50 / p95), real-time factor. Accuracy: the cluster/diar_profiles.py score:
80 ms frames where the reference has exactly one speaker and the diarizer exactly one, share
attributed correctly under the best one-to-one label mapping; plus missed speech.

  python scripts/diar_only_g2b.py --provider cpu --run cpu-4t
  python scripts/diar_only_g2b.py --provider cpu --chunk-len 12 --run cpu-4t-chunk12
  scratch/venv-ov/bin/python scripts/diar_only_g2b.py --provider openvino:CPU --run ov-cpu
  scratch/venv-ov/bin/python scripts/diar_only_g2b.py --provider openvino:GPU --run ov-igpu

For openvino:GPU the run also measures the Intel GPU's busy share (i915 rc6 residency): a run that
leaves the iGPU idle fell back to the CPU and is a failed iGPU experiment, whatever it reports.
Results are appended to reports/g2b/diar-only.json.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "reports" / "g2b" / "diar-only.json"
WAV, RTTM = ROOT / "testdata/ES2004a.Mix-Headset.wav", ROOT / "testdata/ES2004a.rttm"
RC6 = Path("/sys/class/drm/card2/gt/gt0/rc6_residency_ms")


def igpu_idle_ms() -> float | None:
    for p in [RC6, *Path("/sys/class/drm").glob("card*/gt/gt0/rc6_residency_ms")]:
        try:
            return float(p.read_text())
        except OSError:
            continue
    return None


def score(P: np.ndarray, R: np.ndarray) -> dict:
    n = min(len(P), len(R))
    H, RR = P[:n] > 0.5, R[:n]
    both = (RR.sum(1) == 1) & (H.sum(1) == 1)
    hy, rf = H[both].argmax(1), RR[both].argmax(1)
    best = max(sum(np.sum((hy == h) & (rf == perm[h])) for h in range(H.shape[1]) if h < len(perm))
               for perm in itertools.permutations(range(RR.shape[1]), min(RR.shape[1], H.shape[1])))
    miss = float(np.mean(H[RR.any(1)].sum(1) == 0))
    return {"frame_accuracy": round(100 * best / max(int(both.sum()), 1), 2), "missed_speech": round(100 * miss, 2),
            "frames_scored": int(both.sum()), "speakers_used": int((H.sum(0) > 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="cpu")
    ap.add_argument("--run", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--chunk-len", type=int, default=6)
    ap.add_argument("--spinning", choices=["on", "off"], default="off")
    ap.add_argument("--pin", choices=["on", "off"], default="on")
    ap.add_argument("--seconds", type=float, default=0, help="smoke test: only the first N s")
    a = ap.parse_args()
    if a.provider == "openvino:GPU":                 # one run per OpenVINO GPU device (iGPU / NVIDIA)
        import subprocess
        from onnxruntime.capi import _pybind_state as C
        devs = [d for d in C.get_available_openvino_device_ids() if d.startswith("GPU")]
        for dev in devs or ["GPU"]:
            args = [sys.executable, __file__, "--provider", f"openvino:{dev}", "--run", f"{a.run}-{dev}",
                    "--threads", str(a.threads), "--chunk-len", str(a.chunk_len), "--spinning", a.spinning,
                    "--pin", a.pin] + (["--seconds", str(a.seconds)] if a.seconds else [])
            subprocess.run(args)
        return
    import soundfile as sf
    import onnxruntime as ort
    from lcf import cpu_topology
    from lcf.config import load_settings
    from lcf.diar.sortformer import StreamingSortformer

    s = load_settings()
    model = str(s.runtime.models_path / s.models["diar"]["sortformer"]["file"])
    audio, sr = sf.read(str(WAV), dtype="float32")
    assert sr == 16000
    if a.seconds:
        audio = audio[:int(a.seconds * 16000)]
    T = int(len(audio) / 16000 / 0.08) + 50
    spk, R = {}, np.zeros((T, 8), bool)
    for line in open(RTTM):
        f = line.split()
        s0, du = float(f[3]), float(f[4])
        k = spk.setdefault(f[7], len(spk))
        R[int(s0 / 0.08):int((s0 + du) / 0.08), k] = True
    R = R[:, :len(spk)]

    pins = cpu_topology.plan(True, a.pin, "off")
    t_load = time.perf_counter()
    with cpu_topology.thread_affinity(pins["diar"]):
        d = StreamingSortformer(model, a.provider, a.chunk_len, 7, 188, 188, 144, num_threads=a.threads,
                                allow_spinning=a.spinning == "on")
    cpu_topology.set_affinity(pins["diar"])
    load_s = time.perf_counter() - t_load
    rc0, t0 = igpu_idle_ms(), time.perf_counter()
    fr = []
    try:
        for i in range(0, len(audio), 1600):        # 100 ms pieces, like the engine
            fr += d.feed(audio[i:i + 1600])
        fr += d.flush()
    except Exception as e:                           # record the failure as the result
        msg = str(e)
        row = {"run": a.run, "provider_requested": a.provider, "providers_in_session": d.sess.get_providers(),
               "ort_version": ort.__version__, "error": msg[msg.find("Exception from"):][:400] or msg[:400],
               "steps_before_error": len(d.step_ms), "when": time.strftime("%Y-%m-%d %H:%M:%S")}
        try:
            from onnxruntime.capi import _pybind_state as C
            row["openvino_devices"] = C.get_available_openvino_device_ids()
        except Exception:
            pass
        if a.provider.startswith("openvino:GPU"):
            row["igpu_verdict"] = "FAILED iGPU experiment: inference error on the GPU device"
        save(row, a.seconds)
        raise SystemExit(1)
    wall = time.perf_counter() - t0
    rc1 = igpu_idle_ms()
    P = np.concatenate([x.probs for x in fr])
    st = np.asarray(d.step_ms[5:])                  # first steps include graph compilation
    row = {"run": a.run, "provider_requested": a.provider, "providers_in_session": d.sess.get_providers(),
           "ort_version": ort.__version__, "threads": a.threads, "chunk_len": a.chunk_len,
           "spinning": a.spinning, "pinned": pins["diar"], "load_s": round(load_s, 2),
           "audio_s": round(len(audio) / 16000, 1), "wall_s": round(wall, 1),
           "rtf": round(wall / (len(audio) / 16000), 3),
           "step_ms_p50": round(float(np.percentile(st, 50)), 1), "step_ms_p95": round(float(np.percentile(st, 95)), 1),
           "step_len_s": round(a.chunk_len * 0.08, 2), "first_steps_ms": [round(x, 1) for x in d.step_ms[:5]],
           **score(P, R), "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    if a.provider.startswith("openvino"):
        try:
            from onnxruntime.capi import _pybind_state as C
            row["openvino_devices"] = C.get_available_openvino_device_ids()
        except Exception as e:
            row["openvino_devices"] = f"unknown ({e})"
        row["session_provider_options"] = {k: v for k, v in d.sess.get_provider_options().items()
                                           if k.startswith("OpenVINO")}
    if rc0 is not None and rc1 is not None:
        row["igpu_busy_share"] = round(max(0.0, 1 - (rc1 - rc0) / (wall * 1000)), 3)
    if a.provider.startswith("openvino:GPU"):
        busy = row.get("igpu_busy_share")
        row["igpu_verdict"] = ("ran on the iGPU" if busy is not None and busy > 0.2 else
                               "FAILED iGPU experiment: the Intel iGPU stayed idle (CPU fallback or another GPU)")
    save(row, a.seconds)


def save(row: dict, smoke: float) -> None:
    print(json.dumps(row, indent=1))
    if smoke:
        return
    rows = json.loads(OUT.read_text()) if OUT.exists() else []
    rows = [r for r in rows if r["run"] != row["run"]] + [row]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
