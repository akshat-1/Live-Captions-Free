"""G2b: max_wait from the measured diarizer lag, the backlog watchdog, and when they may run."""
import pytest

from lcf.engine import real_time_1x
from lcf.fusion.pacing import AdaptiveWait, BacklogWatchdog


def test_formula_and_clamps():
    a = AdaptiveWait(300)
    assert a.formula(1.5) == 1500 + 300 + 200
    assert a.formula(0.2) == 1500                      # floor
    assert a.formula(9.0) == 4000                      # ceiling


def test_no_change_before_60_s_of_samples_then_every_10_s():
    a = AdaptiveWait(300, start_ms=2500)
    for i in range(59):
        a.add(float(i), 1.0)
        assert a.update(float(i)) is None
    a.add(60.0, 1.0)
    assert a.update(60.0) == 1500                       # 1.0 + 0.3 + 0.2 s
    a.add(65.0, 3.0)
    assert a.update(65.0) is None                       # < 10 s since the last update


def test_wait_goes_down_as_well_as_up():
    a = AdaptiveWait(300, start_ms=2500)
    t = 0.0
    for _ in range(130):                                # slow diarizer: ~2.2 s staleness
        a.add(t, 2.2)
        t += 0.5
    assert a.update(t) == 2700
    for _ in range(130):                                # it speeds up: old samples age out
        a.add(t, 1.2)
        t += 0.5
    assert a.update(t) == 1700


def series(dog, values, max_wait=2000, t0=0.0):
    fired = []
    for i, v in enumerate(values):
        if dog.sample(t0 + i, v, max_wait):
            fired.append(i)
    return fired


def test_watchdog_fires_on_a_steady_rise_above_max_wait():
    d = BacklogWatchdog()
    assert series(d, [2100 + 200 * i for i in range(10)]) == [9]


def test_watchdog_not_after_9_s():
    assert series(BacklogWatchdog(), [2100 + 200 * i for i in range(9)]) == []


def test_watchdog_tolerates_one_flat_sample():
    vals = [2100 + 200 * i for i in range(10)]
    vals[5] = vals[4]                                   # one flat sample: 8 of 9 still rise
    assert series(BacklogWatchdog(), vals) == [9]


def test_watchdog_quiet_when_flat_or_recovering_or_below_max_wait():
    assert series(BacklogWatchdog(), [3000] * 20) == []                       # high but flat
    assert series(BacklogWatchdog(), [5000 - 100 * i for i in range(20)]) == []   # recovering
    assert series(BacklogWatchdog(), [500 + 100 * i for i in range(12)]) == []  # rising, below 2 s
    saw = [1000 + (900 if i % 2 else 0) for i in range(30)]                   # gated sawtooth
    assert series(BacklogWatchdog(), saw) == []


def test_watchdog_ignores_a_3_s_stall_that_recovers():
    vals = [1200] * 10 + [2200, 3200, 4200] + [1500, 1200, 1200] + [1200] * 10
    assert series(BacklogWatchdog(), vals) == []


def test_watchdog_clears_and_cools_down():
    d = BacklogWatchdog(cooldown_s=300)
    rise = [2100 + 200 * i for i in range(10)]
    assert series(d, rise) == [9]
    assert d.active
    series(d, [3900 - 300 * i for i in range(10)], t0=10)       # recovers: warning cleared
    assert not d.active
    assert series(d, [2100 + 200 * i for i in range(12)], t0=20) == []   # within the cooldown
    assert series(d, [2100 + 200 * i for i in range(12)], t0=400) != []  # after it


class Src:
    def __init__(self, realtime, pace=None):
        self.realtime = realtime
        if pace is not None:
            self.pace = pace


@pytest.mark.parametrize("src, ok", [
    (Src(True), True),                    # live capture (no pacing attribute)
    (Src(True, 0.0), True),               # live capture
    (Src(True, 1.0), True),               # 1x replay
    (Src(True, 0.5), False),              # slowed replay
    (Src(True, 2.0), False),              # faster replay
    (Src(False, 0.0), False),             # max-speed replay
])
def test_only_real_time_1x_feeds_adapt(src, ok):
    assert real_time_1x(src) is ok


def test_max_speed_replay_has_no_pacing_and_keeps_its_wait():
    from lcf.config import load_settings
    from lcf.engine import Engine
    from lcf.sinks.jsonl import MemorySink
    from tests.test_diar_vad_gate import ASR, IndexDiar, IndexSource, ScheduleVAD
    s = load_settings(fusion={"adaptive_wait": "on"}, speakers={"enabled": False},
                      vocabulary={"enabled": False}, echo={"enabled": False})
    eng = Engine(s, [IndexSource(total_s=5)], [MemorySink()], asr=ASR(),
                 diar_factory=lambda: IndexDiar(), vad_factory=lambda: ScheduleVAD())
    st = next(iter(eng.streams.values()))
    assert st.pacing is None
    eng.run(max_seconds=30)
    assert eng.fusion.streams[st.source.stream_id].max_wait_ms == s.fusion.max_wait_ms


def test_live_feed_gets_pacing_with_the_switch():
    from lcf.config import load_settings
    from lcf.engine import Engine
    from lcf.sinks.jsonl import MemorySink
    from tests.test_diar_vad_gate import ASR, IndexDiar, IndexSource, ScheduleVAD
    for sw, adapt in (("on", True), ("off", False)):
        s = load_settings(fusion={"adaptive_wait": sw}, speakers={"enabled": False},
                          vocabulary={"enabled": False}, echo={"enabled": False})
        eng = Engine(s, [IndexSource(total_s=1, realtime=True, pace=1.0)], [MemorySink()], asr=ASR(),
                     diar_factory=lambda: IndexDiar(), vad_factory=lambda: ScheduleVAD())
        p = next(iter(eng.streams.values())).pacing
        assert p is not None                           # lag / backlog are always recorded live
        assert (p["adapt"] is not None) is adapt and (p["dog"] is not None) is adapt
