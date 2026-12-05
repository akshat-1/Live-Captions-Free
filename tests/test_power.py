"""G2b round 2: pinning on any power source, spinning only on mains; the diarizer session follows the
power source (amendment 4: pinned on battery too)."""
import sys
import time

import pytest

from lcf import cpu_topology as T
from lcf import power
from lcf.config import load_settings
from lcf.diar.sortformer import spinning
from tests.test_cpu_topology import ALL12, SIB, fake_sys


def supplies(root, **kinds):
    for name, (kind, online) in kinds.items():
        d = root / name
        d.mkdir(parents=True)
        (d / "type").write_text(kind + "\n")
        if online is not None:
            (d / "online").write_text(f"{online}\n")
    return root


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="sysfs")
def test_on_ac(tmp_path):
    assert power.on_ac(supplies(tmp_path / "a", ADP1=("Mains", 1), BAT0=("Battery", None))) is True
    assert power.on_ac(supplies(tmp_path / "b", ADP1=("Mains", 0), BAT0=("Battery", None),
                                ucsi=("USB", 0))) is False
    assert power.on_ac(supplies(tmp_path / "c", ADP1=("Mains", 0), BAT0=("Battery", None),
                                ucsi=("USB", 1))) is True          # charging over USB-C
    assert power.on_ac(supplies(tmp_path / "d", ADP1=("Mains", 1))) is None   # desktop: unknown
    assert power.on_ac(tmp_path / "missing") is None


def test_plan_pins_on_mains_and_on_battery(tmp_path):
    root = fake_sys(tmp_path, core="0-7", atom="8-11", siblings=SIB)
    for ac in (True, None, False):
        assert T.plan(True, "auto", "off", root, ALL12, ac=ac)["diar"] == [0, 2, 4, 6]
    assert T.plan(True, "off", "off", root, ALL12, ac=False)["diar"] is None
    assert T.plan(False, "auto", "off", root, ALL12, ac=False)["diar"] is None   # GPU diarizer


def test_spinning_follows_the_power_source():
    d = load_settings(diar={"provider": "cpu"}).diar
    assert spinning(d, True) is True and spinning(d, None) is True and spinning(d, False) is False
    assert spinning(load_settings(diar={"provider": "cpu", "allow_spinning": "on"}).diar, False) is True
    assert spinning(load_settings(diar={"provider": "cpu", "allow_spinning": "off"}).diar, True) is False
    assert spinning(load_settings(diar={"provider": "cuda"}).diar, False) is None


def test_engine_rebuilds_the_cpu_session_when_unplugged_and_replugged(monkeypatch):
    import lcf.engine as E
    from lcf.engine import Engine
    from lcf.sinks.jsonl import MemorySink
    from tests.test_diar_vad_gate import ASR, IndexDiar, IndexSource, ScheduleVAD

    state = {"ac": True}
    monkeypatch.setattr(power, "on_ac", lambda root=None: state["ac"])

    class D(IndexDiar):
        provider_in_use = "CPUExecutionProvider"

        def __init__(self):
            super().__init__()
            self.installed = []

        def new_session(self, provider, allow_spinning=None):
            return ("sess", None, "CPUExecutionProvider", allow_spinning)

        def install(self, b):
            self.installed.append(b[3])
    d = D()
    s = load_settings(runtime={"profile": "gpu-lite"}, speakers={"enabled": False},
                      vocabulary={"enabled": False}, echo={"enabled": False})
    s.diar.provider = "cpu"                                  # as apply_profile does for gpu-lite
    eng = Engine(s, [IndexSource(total_s=1)], [MemorySink()], asr=ASR(), diar_factory=lambda: d,
                 vad_factory=lambda: ScheduleVAD())
    assert eng.power_auto and eng._power is True
    gen = eng._pin_gen
    state["ac"] = False
    eng._check_power()
    for _ in range(200):
        if d.installed:
            break
        time.sleep(0.01)
    assert d.installed == [False]                            # battery: spinning off
    assert eng.power_events[-1][1] is False
    if E.cpu_topology.available() and eng.pins["why"] != "no hybrid CPU topology found (or not Linux)":
        assert eng.pins["diar"] and eng._pin_gen == gen + 1   # still pinned on battery
    state["ac"] = True
    eng._power_checked = 0.0
    eng._check_power()
    for _ in range(200):
        if len(d.installed) == 2:
            break
        time.sleep(0.01)
    assert d.installed == [False, True]                      # mains again: spinning on
