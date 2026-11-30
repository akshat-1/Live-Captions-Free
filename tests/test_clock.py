from lcf.clock import SessionClock, StreamTimeline

SR = 16000
BLOCK = 320


def run(timeline, clock, seconds, ppm=0.0, jitter=None, gap_at=None, gap_s=0.0):
    """Simulate blocks arriving from a device whose clock runs `ppm` fast/slow."""
    t_dev = 0.0
    sample = 0
    errs = []
    n = int(seconds * SR / BLOCK)
    for i in range(n):
        t_dev += BLOCK / SR * (1 + ppm * 1e-6)
        if gap_at is not None and i == gap_at:
            t_dev += gap_s
        j = jitter(i) if jitter else 0.0
        arrival_ns = clock.start_ns + int((t_dev + j) * 1e9)
        timeline.on_block(sample, BLOCK, arrival_ns)
        sample += BLOCK
        errs.append(timeline.time_of(sample) - t_dev)
    return errs


def test_non_realtime_is_sample_based():
    c = SessionClock(start_ns=0)
    tl = StreamTimeline(c, realtime=False)
    assert tl.on_block(16000, 320, 123) == 1.0
    assert tl.time_of(32000) == 2.0


def test_drift_of_100ppm_is_corrected():
    c = SessionClock(start_ns=0)
    tl = StreamTimeline(c, SR, max_drift_s=0.02, window_s=5)
    errs = run(tl, c, seconds=600, ppm=100)          # 100 ppm over 10 min = 60 ms of drift
    assert tl.reanchors >= 2
    assert max(abs(e) for e in errs[len(errs) // 10:]) < 0.03


def test_jitter_does_not_cause_reanchors():
    import random
    rnd = random.Random(1)
    c = SessionClock(start_ns=0)
    tl = StreamTimeline(c, SR, max_drift_s=0.02, window_s=5)
    errs = run(tl, c, seconds=120, jitter=lambda i: rnd.uniform(0, 0.015))
    assert tl.reanchors == 0 and tl.gaps == 0
    assert max(abs(e) for e in errs) < 0.02


def test_pause_gap_is_detected_quickly():
    c = SessionClock(start_ns=0)
    tl = StreamTimeline(c, SR, max_drift_s=0.02, window_s=5)
    errs = run(tl, c, seconds=30, gap_at=500, gap_s=2.0)   # source paused for 2 s at t=10 s
    assert tl.gaps == 1
    after = errs[500 + 40:]                                 # within ~0.8 s of resuming
    assert max(abs(e) for e in after) < 0.03
