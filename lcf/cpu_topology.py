"""Which CPUs are performance cores (Milestone G2b: keep the CPU diarizer on the fast cores).

Linux only (``os.sched_setaffinity``); everywhere else every function returns None / False and the
caller carries on unpinned. On Linux, pid 0 means *the calling thread*, so pinning is per thread.
ONNX Runtime's worker threads copy the mask of the thread that creates the session, so a model's
session is created inside `thread_affinity(cpus)` to keep its workers there too.
"""
from __future__ import annotations

import contextlib
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)
FREQ_GAP = 0.15         # slower group must be at least this much slower to count as "other" cores


def parse_cpu_list(text: str) -> set[int]:
    """'0-3,8,10-11' -> {0, 1, 2, 3, 8, 10, 11}."""
    out: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def _read_list(path: Path) -> set[int] | None:
    try:
        return parse_cpu_list(path.read_text())
    except (OSError, ValueError):
        return None


def available() -> bool:
    return hasattr(os, "sched_setaffinity") and hasattr(os, "sched_getaffinity")


def perf_and_other_cpus(sys_root: str = "/sys", allowed: set[int] | None = None
                        ) -> tuple[list[int], list[int]] | None:
    """(performance CPUs, other CPUs) of a hybrid processor, or None (not hybrid, not Linux, or
    the topology can't be read). Intel hybrid parts list them under /sys/devices/cpu_core and
    cpu_atom; otherwise the CPUs with the clearly highest maximum frequency are the fast ones."""
    if allowed is None:
        if not available():
            return None
        try:
            allowed = set(os.sched_getaffinity(0))
        except OSError:
            return None
    root = Path(sys_root)
    perf = _read_list(root / "devices/cpu_core/cpus")
    other = _read_list(root / "devices/cpu_atom/cpus")
    if not perf or not other:
        freqs: dict[int, int] = {}
        for cpu in sorted(allowed):
            try:
                freqs[cpu] = int((root / f"devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq")
                                 .read_text().strip())
            except (OSError, ValueError):
                return None
        if not freqs:
            return None
        top = max(freqs.values())
        perf = {c for c, f in freqs.items() if f >= top * (1 - FREQ_GAP)}
        other = set(freqs) - perf
    perf, other = perf & allowed, other & allowed
    if not perf or not other:
        return None
    return sorted(perf), sorted(other)


def one_per_core(cpus: list[int], sys_root: str = "/sys") -> list[int]:
    """Keep one hardware thread per physical core (the lowest-numbered sibling)."""
    root = Path(sys_root)
    out, seen = [], set()
    for cpu in sorted(cpus):
        sib = _read_list(root / f"devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") or {cpu}
        key = min(sib)
        if key in seen:
            continue
        seen.add(key)
        out.append(cpu)
    return out


def set_affinity(cpus) -> bool:
    """Pin the calling thread; False (and nothing changes) where that isn't possible."""
    if not cpus or not available():
        return False
    try:
        os.sched_setaffinity(0, set(cpus))
        return True
    except (OSError, ValueError) as e:
        log.debug("could not pin thread to %s: %s", cpus, e)
        return False


def get_affinity() -> set[int] | None:
    if not available():
        return None
    try:
        return set(os.sched_getaffinity(0))
    except OSError:
        return None


@contextlib.contextmanager
def thread_affinity(cpus):
    """Temporarily pin the calling thread (e.g. while a model session creates its workers)."""
    old = get_affinity() if cpus else None
    ok = old is not None and set_affinity(cpus)
    try:
        yield ok
    finally:
        if ok and old:
            set_affinity(old)


def plan(diar_on_cpu: bool, pin_cores: str, pin_other: str, sys_root: str = "/sys",
         allowed: set[int] | None = None, ac: bool | None = None) -> dict:
    """Decide the CPU sets: {"diar": [...] | None, "other": [...] | None, "why": str}.
    pin_cores "auto": the diarizer on the CPU, on mains and on battery (G2b round 2, amendment 4:
    unpinned on battery its threads land on the efficiency cores and it falls far behind). `ac` is
    kept for the caller's logs; only spinning depends on it."""
    want_diar = pin_cores == "on" or (pin_cores == "auto" and diar_on_cpu)
    want_other = pin_other == "on"
    out: dict = {"diar": None, "other": None, "why": ""}
    if not (want_diar or want_other):
        out["why"] = "off"
        return out
    split = perf_and_other_cpus(sys_root, allowed)
    if split is None:
        out["why"] = "no hybrid CPU topology found (or not Linux)"
        return out
    perf, other = split
    diar = one_per_core(perf, sys_root)
    if want_diar:
        out["diar"] = diar
    if want_other:
        out["other"] = sorted((set(perf) | set(other)) - set(diar))
    out["why"] = f"performance cores {perf}, other {other}"
    return out
