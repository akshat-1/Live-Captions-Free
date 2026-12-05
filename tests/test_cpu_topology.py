"""G2b: performance-core detection and thread pinning (fake /sys trees)."""
import os
import threading

import pytest

from lcf import cpu_topology as T


def fake_sys(tmp_path, core=None, atom=None, freqs=None, siblings=None):
    root = tmp_path / "sys"
    if core is not None:
        (root / "devices/cpu_core").mkdir(parents=True)
        (root / "devices/cpu_core/cpus").write_text(core)
    if atom is not None:
        (root / "devices/cpu_atom").mkdir(parents=True)
        (root / "devices/cpu_atom/cpus").write_text(atom)
    for cpu, f in (freqs or {}).items():
        d = root / f"devices/system/cpu/cpu{cpu}/cpufreq"
        d.mkdir(parents=True)
        (d / "cpuinfo_max_freq").write_text(str(f))
    for cpu, s in (siblings or {}).items():
        d = root / f"devices/system/cpu/cpu{cpu}/topology"
        d.mkdir(parents=True, exist_ok=True)
        (d / "thread_siblings_list").write_text(s)
    return str(root)


ALL12 = set(range(12))
SIB = {**{c: f"{c - c % 2}-{c - c % 2 + 1}" for c in range(8)}, **{c: str(c) for c in range(8, 12)}}


def test_parse_cpu_list():
    assert T.parse_cpu_list("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}


def test_intel_hybrid_split_and_one_thread_per_core(tmp_path):
    root = fake_sys(tmp_path, core="0-7", atom="8-11", siblings=SIB)
    perf, other = T.perf_and_other_cpus(root, ALL12)
    assert perf == list(range(8)) and other == [8, 9, 10, 11]
    assert T.one_per_core(perf, root) == [0, 2, 4, 6]


def test_frequency_fallback(tmp_path):
    root = fake_sys(tmp_path, freqs={**{c: 4600000 for c in range(8)}, **{c: 3400000 for c in range(8, 12)}})
    perf, other = T.perf_and_other_cpus(root, ALL12)
    assert perf == list(range(8)) and other == [8, 9, 10, 11]


def test_small_frequency_differences_are_not_hybrid(tmp_path):
    # e.g. "preferred cores" with a slightly higher boost clock: not performance vs efficiency
    root = fake_sys(tmp_path, freqs={0: 5000000, 1: 4900000, 2: 4800000, 3: 4750000})
    assert T.perf_and_other_cpus(root, {0, 1, 2, 3}) is None


def test_none_when_unreadable_or_uniform(tmp_path):
    assert T.perf_and_other_cpus(str(tmp_path / "nothing"), ALL12) is None
    root = fake_sys(tmp_path, freqs={c: 3000000 for c in range(4)})
    assert T.perf_and_other_cpus(root, {0, 1, 2, 3}) is None


def test_none_without_sched_setaffinity(monkeypatch):
    monkeypatch.delattr(os, "sched_setaffinity", raising=False)
    assert T.perf_and_other_cpus() is None
    assert T.set_affinity([0]) is False
    with T.thread_affinity([0]) as ok:
        assert ok is False


def test_plan_switches(tmp_path):
    root = fake_sys(tmp_path, core="0-7", atom="8-11", siblings=SIB)
    p = T.plan(True, "auto", "off", root, ALL12)
    assert p["diar"] == [0, 2, 4, 6] and p["other"] is None       # diarizer only by default
    p = T.plan(False, "auto", "off", root, ALL12)                  # diarizer on the GPU: nothing
    assert p["diar"] is None and p["other"] is None
    p = T.plan(True, "off", "on", root, ALL12)                     # experimental switch alone
    assert p["diar"] is None and p["other"] == [1, 3, 5, 7, 8, 9, 10, 11]


@pytest.mark.skipif(not T.available(), reason="Linux only")
def test_pinning_is_per_thread_and_main_thread_untouched():
    before = T.get_affinity()
    target = {min(before)}
    seen = {}

    def worker():
        with T.thread_affinity(target):
            seen["inside"] = T.get_affinity()
        seen["after"] = T.get_affinity()

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert seen["inside"] == target
    assert seen["after"] == before
    assert T.get_affinity() == before                 # the calling (main) thread never moved


@pytest.mark.skipif(not T.available(), reason="Linux only")
def test_engine_pins_only_what_its_switches_say(monkeypatch):
    """pin_other_threads=off leaves the speech-model thread alone; the main thread is pinned only
    while the diarizer session is created (its workers copy that mask), then restored."""
    from lcf import engine as E
    calls = []
    monkeypatch.setattr(E.cpu_topology, "plan", lambda *a, **k: {"diar": [0], "other": None, "why": "test"})
    monkeypatch.setattr(E.cpu_topology, "set_affinity",
                        lambda cpus: calls.append((threading.current_thread().name, cpus)) or bool(cpus))
    from tests.test_diar_vad_gate import ASR, IndexDiar, IndexSource, ScheduleVAD
    from lcf.config import load_settings
    from lcf.sinks.jsonl import MemorySink
    s = load_settings(speakers={"enabled": False}, vocabulary={"enabled": False}, echo={"enabled": False})
    eng = E.Engine(s, [IndexSource(total_s=3)], [MemorySink()], asr=ASR(),
                   diar_factory=lambda: IndexDiar(), vad_factory=lambda: ScheduleVAD())
    main = T.get_affinity()
    eng.run(max_seconds=30)
    by = {}
    for name, cpus in calls:
        if cpus:
            by.setdefault(name, []).append(set(cpus))
    assert set(by) == {"MainThread", "diar"}             # no "asr" / "speakers"
    assert by["diar"] == [{0}]
    assert by["MainThread"] == [{0}, main]                # during session creation, then restored
    assert T.get_affinity() == main
