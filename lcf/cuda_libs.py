"""Make CUDA 13 + cuDNN 9 shared libraries visible before ONNX Runtime / sherpa-onnx load them.

LD_LIBRARY_PATH is only read at process start, so instead we dlopen the libraries by absolute path
with RTLD_GLOBAL; later dlopen() calls by soname (from ORT's CUDA provider) then reuse them.
This lets us borrow the copies inside an existing PyTorch venv instead of installing ~2 GB again.
"""
from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

# dependency order matters: runtime first, cuDNN sub-libraries last
_ORDER = [
    "libcudart.so", "libnvrtc.so", "libcublasLt.so", "libcublas.so", "libcufft.so", "libcurand.so",
    "libnvJitLink.so", "libcusparse.so", "libcudnn.so", "libcudnn_graph.so", "libcudnn_ops.so",
    "libcudnn_cnn.so", "libcudnn_adv.so", "libcudnn_engines_runtime_compiled.so",
    "libcudnn_engines_precompiled.so", "libcudnn_heuristic.so",
]
_loaded = False


def preload(dirs: list[str]) -> list[str]:
    """dlopen known CUDA libs found in ``dirs``; returns the paths that were loaded."""
    global _loaded
    if _loaded:
        return []
    if os.name == "nt":                         # Windows: let ORT find the DLLs in these folders
        for d in dirs:
            p = Path(os.path.expanduser(d))
            if p.is_dir():
                os.add_dll_directory(str(p))
        _loaded = True
        return []
    if not Path("/proc").exists() and not any(Path(os.path.expanduser(d)).is_dir() for d in dirs):
        _loaded = True                          # macOS: no CUDA
        return []
    found: dict[str, Path] = {}
    for d in dirs:
        p = Path(os.path.expanduser(d))
        if not p.is_dir():
            continue
        for f in sorted(p.iterdir()):
            for stem in _ORDER:
                if f.name.startswith(stem + ".") and stem not in found:
                    found[stem] = f
    loaded = []
    for stem in _ORDER:
        if stem in found:
            try:
                ctypes.CDLL(str(found[stem]), mode=ctypes.RTLD_GLOBAL)
                loaded.append(str(found[stem]))
            except OSError as e:  # optional libs may have unmet deps; ORT reports what it needs
                log.debug("could not preload %s: %s", found[stem], e)
    _loaded = True
    return loaded


# Two ONNX Runtime builds live in this program: sherpa-onnx bundles its own, and the diarizer /
# lcf's NeMo runner use the `onnxruntime-gpu` wheel. Both are fine on the CPU in one process, but
# two CUDA providers crash it (measured 2026-12-01). The first runtime to use CUDA owns it; the
# other one must use the CPU (or a worker process) in this process.
_cuda_owner: str | None = None


def claim_cuda(runtime: str) -> bool:
    """runtime: "ort" (onnxruntime wheel) or "sherpa". True if it may use CUDA in this process."""
    global _cuda_owner
    if _cuda_owner is None:
        _cuda_owner = runtime
    return _cuda_owner == runtime


def cuda_owner() -> str | None:
    return _cuda_owner
