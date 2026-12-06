"""lcf-doctor: system checks for Live-Captions-Free.

  lcf-doctor                    every check (after setup)
  lcf-doctor --verify-models    also check every model file's SHA-256 (slower)
  lcf-doctor --json             machine-readable
  python -m lcf.doctor --stage preflight   before setup: standard library only, any Python 3.8+

Each check prints OK, WARN (works, with a limitation) or FAIL (will not work), and how to fix it.
Exit code 1 if anything failed. Nothing is sent anywhere except, when the network is checked,
a plain HEAD request to the download sites (huggingface.co, github.com, pypi.org).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GB = 1024 ** 3
OK, WARN, FAIL, INFO = "ok", "warn", "fail", "info"

# setup needs: the Python environment (~2.5 GB with the GPU runtime and Qt) plus the models
ENV_GB = 2.5
MODELS_GB_CPU = 1.3
MODELS_GB_GPU = 2.2 + 2.4          # fp16 speech model is converted from the 2.4 GB fp32 one, then that is removed


class Report:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, area: str, status: str, msg: str, fix: str = "") -> None:
        self.items.append({"check": area, "status": status, "detail": msg, "fix": fix})

    @property
    def failed(self) -> bool:
        return any(i["status"] == FAIL for i in self.items)


def run(cmd: list[str], timeout: float = 8.0) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


# ---- preflight checks (standard library only) -------------------------------------------------

def check_os(r: Report) -> None:
    sysname, arch = platform.system(), platform.machine().lower()
    if sysname == "Linux":
        distro = ""
        try:
            for line in Path("/etc/os-release").read_text().splitlines():
                if line.startswith("PRETTY_NAME="):
                    distro = line.split("=", 1)[1].strip('"')
        except OSError:
            pass
        name = f"Linux {platform.release()} ({distro or 'unknown distribution'}), {arch}"
        if arch in ("x86_64", "amd64"):
            r.add("Operating system", OK, name)
        else:
            r.add("Operating system", WARN, name, "Only x86-64 Linux is tested; ARM may lack GPU packages.")
    elif sysname == "Windows":
        ver = platform.version()               # e.g. 10.0.22631
        try:
            build = int(ver.split(".")[2])
        except (IndexError, ValueError):
            build = 0
        name = f"Windows {platform.release()} (build {build or ver}), {arch}"
        if build and build < 20348:
            r.add("Operating system", WARN, name,
                  "Captioning a single app needs Windows 11 (or Windows 10 build 20348+); "
                  "the microphone still works. Update Windows.")
        elif arch not in ("amd64", "x86_64"):
            r.add("Operating system", WARN, name, "Only x64 Windows is tested.")
        else:
            r.add("Operating system", OK, name)
    elif sysname == "Darwin":
        ver = platform.mac_ver()[0] or "?"
        try:
            major = int(ver.split(".")[0])
        except ValueError:
            major = 0
        name = f"macOS {ver}, {arch}"
        if major and major < 13:
            r.add("Operating system", FAIL, name,
                  "macOS 13 (Ventura) or newer is needed to capture app audio (ScreenCaptureKit). Update macOS.")
        else:
            r.add("Operating system", OK, name)
    else:
        r.add("Operating system", FAIL, f"{sysname} {arch}", "Supported: Linux, Windows 10/11, macOS 13+.")


def check_python(r: Report, uv: bool = False) -> None:
    if uv:
        r.add("Python", OK, f"uv {(run(['uv', '--version']) or '').strip()} will provide Python 3.12 for the app")
        return
    v = sys.version_info
    bits = 64 if sys.maxsize > 2 ** 32 else 32
    msg = f"{platform.python_version()} ({bits}-bit) at {sys.executable}"
    if bits != 64:
        r.add("Python", FAIL, msg, "A 64-bit Python 3.11 to 3.14 is needed.")
    elif (3, 11) <= tuple(v[:2]) <= (3, 14):
        r.add("Python", OK, msg)
    elif tuple(v[:2]) > (3, 14):
        r.add("Python", FAIL, msg, "This Python is newer than the app supports: ONNX Runtime has no packages "
              "for it yet. Install Python 3.14 (or 3.11-3.13) alongside it, or install uv: https://docs.astral.sh/uv/")
    else:
        hint = {"Windows": "winget install Python.Python.3.12",
                "Darwin": "brew install python@3.12"}.get(platform.system(), "install python3.12 from your package manager")
        r.add("Python", FAIL, msg, f"Python 3.11 to 3.14 is needed ({hint}), or install uv: https://docs.astral.sh/uv/")


def total_ram() -> int | None:
    try:
        import psutil  # type: ignore
        return int(psutil.virtual_memory().total)
    except ImportError:
        pass
    sysname = platform.system()
    try:
        if sysname == "Linux":
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
        elif sysname == "Darwin":
            out = run(["sysctl", "-n", "hw.memsize"])
            return int(out) if out else None
        elif sysname == "Windows":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))  # type: ignore[attr-defined]
            return int(m.ullTotalPhys)
    except (OSError, ValueError, AttributeError):
        return None
    return None


def check_ram(r: Report) -> None:
    t = total_ram()
    if t is None:
        r.add("Memory", WARN, "could not read the amount of RAM", "At least 8 GB is recommended.")
    elif t < 3.5 * GB:
        r.add("Memory", FAIL, f"{t / GB:.1f} GB RAM", "At least 4 GB is needed (8 GB recommended).")
    elif t < 7.5 * GB:
        r.add("Memory", WARN, f"{t / GB:.1f} GB RAM", "Works, but close other apps; 8 GB is recommended.")
    else:
        r.add("Memory", OK, f"{t / GB:.1f} GB RAM")


def has_avx2() -> bool | None:
    sysname, arch = platform.system(), platform.machine().lower()
    if arch not in ("x86_64", "amd64", "i386", "i686"):
        return None
    try:
        if sysname == "Linux":
            return " avx2" in Path("/proc/cpuinfo").read_text()
        if sysname == "Darwin":
            out = run(["sysctl", "-n", "machdep.cpu.leaf7_features"])
            return "AVX2" in out.upper() if out is not None else None
        if sysname == "Windows":
            import ctypes
            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))  # type: ignore[attr-defined]
    except (OSError, AttributeError):
        return None
    return None


def cpu_name() -> str:
    sysname = platform.system()
    if sysname == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if sysname == "Darwin":
        out = run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out:
            return out.strip()
    return platform.processor() or platform.machine()


def check_cpu(r: Report) -> None:
    n = os.cpu_count() or 0
    msg = f"{cpu_name()}, {n} threads"
    avx2 = has_avx2()
    if n < 4:
        r.add("Processor", WARN, msg, "4 or more CPU threads are recommended; captions may lag without a GPU.")
    elif avx2 is False:
        r.add("Processor", WARN, msg + ", no AVX2", "This CPU lacks AVX2: the CPU models run slowly. Use a GPU if you can.")
    else:
        r.add("Processor", OK, msg + (", AVX2" if avx2 else ""))


def nvidia() -> dict | None:
    out = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free",
               "--format=csv,noheader,nounits"])
    if not out or not out.strip():
        return None
    name, drv, total, free = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    try:
        return {"name": name, "driver": drv, "total_mb": float(total), "free_mb": float(free)}
    except ValueError:
        return {"name": name, "driver": drv, "total_mb": 0.0, "free_mb": 0.0}


def check_gpu(r: Report) -> dict | None:
    g = nvidia()
    if platform.system() == "Darwin":
        r.add("GPU", INFO, "macOS: models run on the CPU (Apple GPU support is planned)")
        return None
    if g is None:
        r.add("GPU", INFO, "no NVIDIA GPU found (or no driver): captions run on the CPU",
              "Optional: an NVIDIA GPU with 2 GB free memory and a current driver makes captions faster.")
        return None
    msg = f"{g['name']}, driver {g['driver']}, {g['free_mb']:.0f} of {g['total_mb']:.0f} MB free"
    if g["free_mb"] < 1500:
        r.add("GPU", WARN, msg, "Under 1.5 GB free: models will run on the CPU. Close other GPU apps for full speed.")
    elif g["free_mb"] < 2100:
        r.add("GPU", OK, msg + " (profile gpu-lite: speaker model on the CPU)")
    else:
        r.add("GPU", OK, msg)
    return g


def models_dir() -> Path:
    try:
        sys.path.insert(0, str(ROOT))
        from lcf import platform as P        # standard library only
        return P.models_dir()
    except Exception:
        return Path.home() / ".cache" / "lcf" / "models"
    finally:
        if sys.path and sys.path[0] == str(ROOT):
            sys.path.pop(0)


def existing_parent(p: Path) -> Path:
    while not p.exists() and p != p.parent:
        p = p.parent
    return p


def check_disk(r: Report, gpu: bool, need_env: bool) -> None:
    mdir = models_dir()
    have_models = (mdir / "nemotron-160ms-int8" / "encoder.int8.onnx").exists()
    want_models = 0.0 if have_models else (MODELS_GB_GPU if gpu else MODELS_GB_CPU)
    venvs = [ROOT / os.environ["LCF_VENV"]] if os.environ.get("LCF_VENV") else [ROOT / ".venv", ROOT / ".venv-lcf"]
    if any((v / "pyvenv.cfg").exists() for v in venvs):
        need_env = False                # set up before: only updates
    want_env = ENV_GB if need_env else 0.0
    targets: dict = {}
    for path, gb in ((existing_parent(venvs[0]), want_env), (existing_parent(mdir), want_models)):
        try:
            dev = os.stat(path).st_dev
        except OSError:
            continue
        free = shutil.disk_usage(path).free
        t = targets.setdefault(dev, {"path": path, "free": free, "need": 0.0})
        t["need"] += gb
    for t in targets.values():
        msg = f"{t['free'] / GB:.1f} GB free on {t['path']}" + (f", setup needs ~{t['need']:.1f} GB" if t["need"] else "")
        if t["free"] < t["need"] * GB:
            r.add("Disk space", FAIL, msg, "Free some space, or put the models (LCF_MODELS_DIR) or the "
                  "environment (LCF_VENV) in a folder on a bigger drive.")
        elif t["free"] < (t["need"] + 2) * GB:
            r.add("Disk space", WARN, msg, "Little space would be left after setup.")
        else:
            r.add("Disk space", OK, msg)


def check_writable(r: Report) -> None:
    for label, p in (("Install folder", ROOT), ("Model folder", models_dir())):
        q = existing_parent(p)
        if os.access(q, os.W_OK):
            r.add(label, OK, str(p))
        else:
            r.add(label, FAIL, f"{p} is not writable",
                  "Move the folder somewhere you own (not Program Files), or set LCF_MODELS_DIR.")


def check_network(r: Report, required: bool) -> None:
    import urllib.request
    bad = []
    for url in ("https://huggingface.co", "https://github.com", "https://pypi.org/simple/"):
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Live-Captions-Free (setup check)"})
            urllib.request.urlopen(req, timeout=10).close()
        except Exception as e:          # noqa: BLE001 - any failure means "not reachable"
            code = getattr(e, "code", None)
            if code is None or code >= 500:
                bad.append(f"{url.split('/')[2]} ({getattr(e, 'reason', e)})")
    if not bad:
        r.add("Internet", OK, "download sites reachable (huggingface.co, github.com, pypi.org)")
    else:
        r.add("Internet", FAIL if required else WARN, "not reachable: " + ", ".join(bad),
              "Setup downloads packages and models once. Check the connection, or set HTTPS_PROXY / "
              "HF_ENDPOINT (a Hugging Face mirror). After setup everything runs offline.")


def check_audio(r: Report) -> None:
    sysname = platform.system()
    if sysname == "Linux":
        missing = [t for t in ("pw-record", "pw-dump") if not shutil.which(t)]
        rt = os.environ.get("XDG_RUNTIME_DIR", "")
        running = bool(rt) and Path(rt, "pipewire-0").exists()
        if missing:
            r.add("Audio capture", WARN, f"PipeWire tools missing: {', '.join(missing)}",
                  "Install them to caption apps (Debian/Ubuntu: pipewire-bin; Fedora: pipewire-utils; Arch: pipewire). "
                  "Files and streams work without them.")
        elif not running:
            r.add("Audio capture", WARN, "PipeWire tools found, but no PipeWire server is running for this user",
                  "App capture needs a PipeWire desktop session (default on current Ubuntu, Fedora, Arch, KDE, GNOME).")
        else:
            r.add("Audio capture", OK, "PipeWire running; pw-record and pw-dump found")
    elif sysname == "Windows":
        r.add("Audio capture", OK, "WASAPI (per-app loopback and microphone)")
    elif sysname == "Darwin":
        r.add("Audio capture", INFO, "ScreenCaptureKit: macOS asks once for Screen & System Audio Recording permission",
              "Allow it for your terminal in System Settings > Privacy & Security, then restart.")


# ---- installed checks (need the package) ------------------------------------------------------

REQUIRED = ["numpy", "onnxruntime", "sherpa_onnx", "kaldi_native_fbank", "pydantic", "rich", "soundfile",
            "websockets", "psutil", "imageio_ffmpeg"]


def check_packages(r: Report) -> bool:
    import importlib
    import importlib.metadata as md
    bad, vers = [], []
    mods = REQUIRED + (["sounddevice"] if platform.system() != "Linux" else [])
    for m in mods:
        try:
            importlib.import_module(m)
        except Exception as e:          # noqa: BLE001 - report every import problem
            bad.append(f"{m} ({type(e).__name__}: {e})")
    try:
        vers.append(f"lcf {md.version('lcf')}")
        vers.append(f"sherpa-onnx {md.version('sherpa-onnx')}")
    except md.PackageNotFoundError:
        bad.append("lcf (not installed)")
    if bad:
        r.add("Python packages", FAIL, "cannot import: " + "; ".join(bad),
              "Re-run the setup (./start.sh --setup-only or start.bat -SetupOnly).")
        return False
    r.add("Python packages", OK, ", ".join(vers))
    return True


def check_runtime(r: Report, gpu: dict | None) -> None:
    import onnxruntime as ort
    try:                                # the same CUDA library folders the service uses
        from lcf import cuda_libs
        from lcf.config import load_settings
        cuda_libs.preload(load_settings().runtime.cuda_lib_dirs)
    except Exception:                   # noqa: BLE001 - a config problem is reported by its own check
        pass
    ort.set_default_logger_severity(4)
    prov = ort.get_available_providers()
    msg = f"ONNX Runtime {ort.__version__}: {', '.join(p.replace('ExecutionProvider', '') for p in prov)}"
    if gpu is None:
        r.add("Inference runtime", OK, msg)
        return
    if "CUDAExecutionProvider" not in prov:
        r.add("Inference runtime", WARN, msg + " (no CUDA)",
              "The GPU is not used. On Linux see README > Setup with an NVIDIA GPU.")
        return
    model = models_dir() / "silero" / "silero_vad.onnx"
    if not model.exists():
        r.add("Inference runtime", OK, msg + " (GPU not tried yet: models missing)")
        return
    try:                                # a real session on the GPU, not just the provider list
        so = ort.SessionOptions()
        so.log_severity_level = 4
        s = ort.InferenceSession(str(model), so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        used = s.get_providers()
    except Exception as e:              # noqa: BLE001
        used, msg = [], msg + f" ({type(e).__name__})"
    if "CUDAExecutionProvider" in used:
        r.add("Inference runtime", OK, msg + "; a GPU session starts")
    else:
        r.add("Inference runtime", WARN, msg + "; but a GPU session fell back to the CPU",
              "CUDA 13 / cuDNN 9 libraries were not found: set [runtime] cuda_lib_dirs "
              "(README > Setup with an NVIDIA GPU).")


def check_ffmpeg(r: Report) -> None:
    exe = shutil.which("ffmpeg")
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:               # noqa: BLE001
            exe = None
    if exe:
        r.add("ffmpeg", OK, exe)
    else:
        r.add("ffmpeg", WARN, "not found", "Needed only to caption files and streams; install ffmpeg.")


def check_overlay(r: Report) -> None:
    try:
        import PySide6
        r.add("Caption bar (Qt)", OK, f"PySide6 {PySide6.__version__}")
        return
    except ImportError:
        pass
    if platform.system() == "Linux" and Path("/usr/bin/python3").exists() and \
            run(["/usr/bin/python3", "-c", "import PySide6"]) is not None:
        r.add("Caption bar (Qt)", OK, "the system's PySide6 (used by lcf-overlay on Linux)")
        return
    r.add("Caption bar (Qt)", WARN, "PySide6 not installed",
          "The caption bar needs it (pip install 'lcf[overlay]', or your distro's pyside6). "
          "The browser extension and lcf-ctl work without it.")


def check_models(r: Report, full: bool) -> None:
    from lcf.cli import models as M
    root = models_dir()
    need = ["nemotron-160ms-int8", "sortformer", "silero", "speaker-emb"]
    miss = [n for n in need if not (root / n).exists()]
    if miss:
        r.add("Models", FAIL, f"missing in {root}: {', '.join(miss)}", "Run: lcf-models fetch  (or the start script)")
        return
    bad = M.verify(root, need, full=full)
    if bad:
        r.add("Models", FAIL, "; ".join(bad[:3]) + (" ..." if len(bad) > 3 else ""),
              "Run: lcf-models fetch  (bad files are downloaded again)")
        return
    gpu_asr = (root / "nemotron-160ms-fp16" / "encoder.onnx").exists()
    size = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / GB
    r.add("Models", OK, f"{root} ({size:.1f} GB{', checksums verified' if full else ''}"
          f"{'; GPU speech model ready' if gpu_asr else ''})")


def check_config_profile(r: Report) -> None:
    try:
        from lcf.config import load_settings
        s = load_settings()
    except Exception as e:              # noqa: BLE001
        r.add("Configuration", FAIL, f"{type(e).__name__}: {e}", "Fix or remove your config.toml (see README > Configuration).")
        return
    r.add("Configuration", OK, f"language {s.runtime.language}, profile {getattr(s.runtime, 'profile', 'auto')}")
    try:
        from lcf.engine import apply_profile
        notes: list[str] = []
        p = apply_profile(s, notes)
        where = f"speech model on {p.asr.provider}, speaker model on {p.diar.provider if p.diar.enabled else 'off'}"
        r.add("Device profile", WARN if notes else OK, where, " ".join(notes))
    except Exception as e:              # noqa: BLE001
        r.add("Device profile", WARN, f"could not resolve: {type(e).__name__}: {e}")


def check_service(r: Report) -> None:
    try:
        from lcf.config import load_settings
        from lcf.server import discover
        port = discover.read()
        if port:
            r.add("Captioning service", OK, f"running on 127.0.0.1:{port}")
            return
        want = load_settings().server.port
    except Exception:                   # noqa: BLE001
        want = 8765
    with socket.socket() as sk:
        try:
            sk.bind(("127.0.0.1", want))
            r.add("Captioning service", OK, f"not running; port {want} is free")
        except OSError:
            r.add("Captioning service", WARN, f"port {want} is used by another program",
                  "The service picks the next free port; the caption bar and extension find it automatically.")


# ---- output -----------------------------------------------------------------------------------

def print_report(r: Report, title: str) -> None:
    color = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None
    if platform.system() == "Windows" and color:
        os.system("")                   # enable ANSI colours in the Windows console
    tag = {OK: (" OK ", "32"), WARN: ("WARN", "33"), FAIL: ("FAIL", "31"), INFO: ("INFO", "36")}
    print(f"\n{title}\n" + "-" * len(title))
    for i in r.items:
        t, c = tag[i["status"]]
        t = f"\033[1;{c}m{t}\033[0m" if color else t
        print(f"[{t}] {i['check']:20s} {i['detail']}")
        if i["fix"] and i["status"] in (WARN, FAIL, INFO):
            print(f"       {'':20s} -> {i['fix']}")
    n = {s: sum(1 for i in r.items if i["status"] == s) for s in (OK, WARN, FAIL)}
    verdict = "ready" if not n[FAIL] else "NOT ready: fix the FAIL items above"
    print(f"\n{n[OK]} ok, {n[WARN]} warning(s), {n[FAIL]} failure(s): {verdict}\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lcf-doctor", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["preflight", "full"], default="full",
                    help="preflight: before setup (standard library only); full: everything")
    ap.add_argument("--gpu", action="store_true", help="preflight: plan disk space for the GPU models")
    ap.add_argument("--no-network", action="store_true", help="skip the internet check")
    ap.add_argument("--verify-models", action="store_true", help="check every model file's SHA-256")
    ap.add_argument("--python-from-uv", action="store_true", help=argparse.SUPPRESS)  # start scripts
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    r = Report()
    check_os(r)
    check_python(r, uv=a.python_from_uv)
    check_cpu(r)
    check_ram(r)
    g = check_gpu(r)
    if a.stage == "preflight":
        check_disk(r, gpu=a.gpu or g is not None, need_env=True)
        check_writable(r)
        check_audio(r)
        if not a.no_network:
            check_network(r, required=True)
    else:
        check_disk(r, gpu=g is not None, need_env=False)
        check_audio(r)
        if check_packages(r):
            check_runtime(r, g)
            check_ffmpeg(r)
            check_overlay(r)
            check_models(r, full=a.verify_models)
            check_config_profile(r)
            check_service(r)
        if not a.no_network and not (models_dir() / "silero").exists():
            check_network(r, required=False)
    if a.json:
        print(json.dumps({"stage": a.stage, "ok": not r.failed, "checks": r.items}, indent=1))
    else:
        print_report(r, "Live-Captions-Free system check" + (" (before setup)" if a.stage == "preflight" else ""))
    return 1 if r.failed else 0


def cli() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli()
