"""Echo guard: stop the call's own audio, picked up by the microphone, from being captioned as "You".

Without headphones the remote people's voices come out of the speakers and back into the mic. The
guard compares, for each mic frame, the loudness envelope of the last second of mic audio with the
remote feed's envelope (searching a 0-400 ms speaker-to-mic delay). When the mic is a delayed copy
of the remote audio (high correlation, remote actually playing), the frame is treated as echo and
muted before the voice detector. The user's own voice does not appear in the remote feed, so it does
not correlate and passes through.

Double talk (the user speaks over the call): during confident echo the guard learns how loud the
echo is relative to the remote audio (the echo gain). When the mic is clearly louder than the echo
alone would be (> `double_talk_ratio` x expected), the user is speaking too: the frame passes.
Cheap: envelopes at 10 ms, a few hundred multiply-adds per frame.
"""
from __future__ import annotations

import numpy as np

SR = 16000
HOP = 160                      # 10 ms envelope resolution


def envelope(x: np.ndarray) -> np.ndarray:
    n = x.shape[0] // HOP
    if n == 0:
        return np.zeros(0, np.float32)
    e = np.sqrt(np.mean(x[:n * HOP].reshape(n, HOP).astype(np.float32) ** 2, axis=1))
    # floor at -80 dBFS: digital silence (a paused call) would otherwise give huge negative logs
    # that dominate the correlation and make unrelated audio look alike
    return np.log(np.maximum(e, 1e-4)).astype(np.float32)


class EchoGuard:
    def __init__(self, threshold: float = 0.7, window_s: float = 1.0, max_lag_s: float = 0.4,
                 min_remote_rms: float = 0.003, hold_s: float = 0.3, double_talk_ratio: float = 2.0) -> None:
        self.threshold = threshold
        self.window_s, self.max_lag_s = window_s, max_lag_s
        self.min_remote_rms = min_remote_rms
        self.hold_frames = int(hold_s / 0.032)
        self._hold = 0
        self.frames = 0
        self.echo_frames = 0
        self.last_corr = 0.0
        self.last_lag_s = 0.0
        self.double_talk_ratio = double_talk_ratio
        self._gains: list[float] = []             # mic/remote level ratio during confident echo
        self.gain: float | None = None
        self._recent: list[float] = []             # last ~1 s of match scores
        self.coupled = False                       # speakers -> mic echo proven in this setup

    # real echo matches strongly most of the time; chance matches between two voices are momentary
    PROVE_WINDOW, PROVE_COUNT, PROVE_CORR = 30, 18, 0.75

    def _sustained(self) -> bool:
        return sum(c >= self.PROVE_CORR for c in self._recent) >= self.PROVE_COUNT

    def check(self, mic: np.ndarray, remote: np.ndarray | None) -> bool:
        """mic: the last `window_s` of microphone audio; remote: the remote feed's audio for the
        same span *plus* `max_lag_s` before it (remote[-len(mic):] is simultaneous). True = echo."""
        self.frames += 1
        echo = self._corr(mic, remote)
        self._recent.append(self.last_corr if remote is not None else 0.0)
        del self._recent[:-self.PROVE_WINDOW]
        if self._sustained():
            self.coupled = True
        if echo and not self.coupled:
            # until this setup has shown sustained echo (speakers -> mic), don't mute: with
            # headphones there is no echo, and two voices can line up by chance for a moment
            echo = False
        if echo and self._local_speech(mic, remote):
            echo, self._hold = False, 0            # the user talks over the call: keep it
        if echo:
            self._hold = self.hold_frames          # bridge short gaps inside an echoed sentence
        elif self._hold > 0:
            self._hold -= 1
            echo = True
        self.echo_frames += int(echo)
        return echo

    def _levels(self, mic: np.ndarray, remote: np.ndarray) -> tuple[float, float]:
        """RMS of the newest 64 ms of mic audio and of the remote audio it would echo (at the lag)."""
        k = 4096                                   # 256 ms: room reverb makes shorter windows noisy
        lag = int(self.last_lag_s * SR)
        r = remote[remote.size - k - lag: remote.size - lag] if lag else remote[-k:]
        return float(np.sqrt(np.mean(mic[-k:] ** 2))), float(np.sqrt(np.mean(r ** 2)) + 1e-6)

    def _local_speech(self, mic: np.ndarray, remote: np.ndarray) -> bool:
        m, r = self._levels(mic, remote)
        ratio = m / r
        # learn the echo gain from confident echo only - and not while the user may be talking
        # (a mic clearly louder than the current estimate would inflate it until double talk
        # could never be detected)
        if self._sustained() and r > self.min_remote_rms and (self.gain is None or ratio < 1.5 * self.gain):
            self._gains.append(ratio)
            del self._gains[:-200]
            self.gain = float(np.percentile(self._gains, 40)) if len(self._gains) >= 5 else None
        if self.gain is None:
            return False
        return m > self.double_talk_ratio * self.gain * r

    def _corr(self, mic: np.ndarray, remote: np.ndarray | None) -> bool:
        if remote is None or remote.size < mic.size or mic.size < HOP * 20:
            return False
        if float(np.sqrt(np.mean(remote[-mic.size:] ** 2))) < self.min_remote_rms:
            return False                           # nothing playing: whatever the mic hears is real
        em = envelope(mic)
        er = envelope(remote)
        n = em.shape[0]
        em = em - em.mean()
        sm = float(np.sqrt(np.dot(em, em)))
        if sm < 1e-3:
            return False
        best, best_lag = -1.0, 0
        max_lag = min(int(self.max_lag_s * SR / HOP), er.shape[0] - n)
        for lag in range(0, max_lag + 1, 2):       # 20 ms steps
            seg = er[er.shape[0] - n - lag: er.shape[0] - lag]
            seg = seg - seg.mean()
            ss = float(np.sqrt(np.dot(seg, seg)))
            if ss < 1e-3:
                continue
            c = float(np.dot(em, seg)) / (sm * ss)
            if c > best:
                best, best_lag = c, lag
        self.last_corr, self.last_lag_s = best, best_lag * HOP / SR
        return best >= self.threshold
