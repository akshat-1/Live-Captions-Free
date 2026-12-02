"""Echo guard: the call's audio coming back through the mic is muted; the user's voice is not."""
import numpy as np

from lcf.echo import EchoGuard

SR = 16000
rng = np.random.default_rng(1)


def fake_speech(seconds, seed):
    """Noise shaped by a random syllable rhythm (3-6 Hz bursts with pauses): speech-like envelopes."""
    r = np.random.default_rng(seed)
    n = int(seconds * SR)
    env = np.zeros(n, np.float32)
    t = 0
    while t < n:
        dur = int(r.uniform(0.08, 0.3) * SR)
        env[t:t + dur] = r.uniform(0.3, 1.0) * np.hanning(min(dur, n - t))
        t += dur + int(r.uniform(0.02, 0.25) * SR)
    floor = r.standard_normal(n).astype(np.float32) * 0.002          # mic / room noise floor
    return r.standard_normal(n).astype(np.float32) * env * 0.1 + floor


def echo_of(x, delay_s=0.15, gain=0.3):
    ir = np.zeros(int(0.2 * SR), np.float32); ir[0] = 1
    ir += (rng.standard_normal(ir.size) * np.exp(-np.arange(ir.size) / 600) * 0.3).astype(np.float32)
    ir /= np.sqrt(np.sum(ir ** 2))
    y = np.convolve(x, ir)[:x.size] * gain
    d = int(delay_s * SR)
    return np.concatenate([np.zeros(d, np.float32), y[:-d]]) + rng.standard_normal(x.size).astype(np.float32) * 1e-3


def muted_share(mic, remote, active, guard=None, start=0):
    g = guard or EchoGuard()
    W, L = SR, int(0.4 * SR)
    flags = []
    for end in range(max(W + L, start), mic.size, 512):
        f = g.check(mic[end - W:end], remote[end - W - L:end])
        if active[end - 512:end].std() > 0.005:
            flags.append(f)
    return float(np.mean(flags)), g


def test_echo_is_muted_other_voices_are_not():
    call = fake_speech(20, 1)
    me = fake_speech(20, 2)
    echo = echo_of(call)
    assert muted_share(echo, call, echo)[0] > 0.9                 # only the call, coming back
    assert muted_share(me, call, me)[0] < 0.05                    # me talking, call playing too
    assert muted_share(me, np.zeros_like(call), me)[0] == 0.0     # nothing playing: never muted


def test_talking_over_the_call_mostly_passes():
    call = fake_speech(30, 3)
    me = fake_speech(30, 4)
    half = call.size // 2
    mic = echo_of(call)
    mic[half:] += me[half:]                                        # first echo only, then I talk too
    g = EchoGuard()
    share, g = muted_share(mic, call, np.where(np.arange(mic.size) >= half, me, 0), g)
    assert g.gain is not None and 0.15 < g.gain < 0.6             # learned the echo level (~0.3)
    assert share < 0.35                                            # most of my speech is kept
