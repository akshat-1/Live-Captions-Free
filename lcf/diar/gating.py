"""Which audio the diarizer has to see (Milestone G2b: voice-detector gating for a CPU diarizer).

The diarizer normally gets every sample. On a CPU that is the most expensive model, and most of a
call is pauses. This gate lets the diarizer skip long stretches of non-speech:

* its own hysteresis on the voice detector's speech probability, more sensitive than the caption
  gate (opens at 0.12, closes below 0.08, same hangover). Every region the caption gate accepts is
  inside this gate's speech: the caption gate opens later and closes earlier on the same numbers;
* before each speech start, `preroll` samples are kept (a speaker change right after a pause);
* after each speech end, `tail` samples are kept, so the diarizer's own look-ahead produces the
  frames that cover the last words (and the fusion's wait after them) before anything is skipped;
* only stretches of at least `min_skip` samples are skipped (shorter gaps are fed: the diarizer's
  context stays natural in normal conversation); a skip run that continues through a long pause is
  extended in whole frames as the voice detector classifies more audio;
* skips start where the diarizer has been fed a whole number of 80 ms frames, so no output frame
  ever spans a cut (the engine maps each frame back to the original audio with one lookup).

The diarizer is never reset at a cut, so speaker identities carry on across pauses.

Thread use: `observe` / `finish` run on the ASR thread, `next_action` / `skipped` on the diarizer
thread; a lock guards the shared state.
"""
from __future__ import annotations

import threading
from collections import deque

FRAME = 1280            # one diarizer output frame (80 ms at 16 kHz)


def tail_samples(chunk_len: int, right_context: int, wait_after_word_ms: int, sr: int = 16000) -> int:
    """Audio to keep after speech ends so the frames covering [end, end + wait_after_word] are
    produced by that audio alone: one step needs (chunk_len + right_context) frames, plus the
    fusion's wait after a word, plus one frame of margin (feature look-ahead)."""
    return int(((chunk_len + right_context) * 0.08 + wait_after_word_ms / 1000 + 0.08) * sr)


class DiarGate:
    def __init__(self, threshold_on: float = 0.12, threshold_off: float = 0.08, hangover: int = 4800,
                 preroll: int = 4800, tail: int = 22720, min_skip: int = 16000, align: int = FRAME) -> None:
        if threshold_off > threshold_on:
            raise ValueError("gate threshold_off must not be above threshold_on")
        self.on, self.off = threshold_on, threshold_off
        self.hangover, self.preroll, self.tail = hangover, preroll, tail
        self.min_skip, self.align = max(min_skip, align), align
        self._lock = threading.Lock()
        self._regions: deque[list] = deque()   # [start, end | None] speech regions (ring samples)
        self._silence = 0                      # samples below threshold_off in the open region
        self.upto = 0                          # audio classified so far (ring samples)
        self.finished = False
        self._skip_end = -1                    # where the last skip ended (a skip run continues there)
        self.skipped_samples = 0
        self.n_skip_runs = 0

    # ---- ASR thread -----------------------------------------------------------------------
    def observe(self, prob: float, start: int, end: int) -> None:
        """One voice-detector frame [start, end) with speech probability `prob`."""
        with self._lock:
            open_ = bool(self._regions) and self._regions[-1][1] is None
            if not open_:
                if prob >= self.on:
                    self._regions.append([start, None])
                    self._silence = 0
            elif prob < self.off:
                self._silence += end - start
                if self._silence >= self.hangover:
                    self._regions[-1][1] = end - self._silence
                    self._silence = 0
            else:
                self._silence = 0
            self.upto = max(self.upto, end)

    def finish(self, end: int) -> None:
        """The stream ended at ring sample `end`: everything up to it is classified."""
        with self._lock:
            if self._regions and self._regions[-1][1] is None:
                self._regions[-1][1] = end
            self.upto = max(self.upto, end)
            self.finished = True

    # ---- diarizer thread ------------------------------------------------------------------
    def next_action(self, cursor: int, fed: int) -> tuple[str, int]:
        """What to do with the audio starting at ring sample `cursor`, the diarizer having been fed
        `fed` samples so far: ("feed", n), ("skip", n) or ("wait", 0). A feed of n may ask for more
        than has arrived; the caller feeds what is there."""
        with self._lock:
            while self._regions and self._regions[0][1] is not None and \
                    self._regions[0][1] + self.tail <= cursor:
                self._regions.popleft()
            nxt = None
            for s, e in self._regions:
                a = s - self.preroll
                if a <= cursor:
                    if e is None:
                        return "feed", max(0, self.upto - cursor)
                    if cursor < e + self.tail:
                        return "feed", e + self.tail - cursor
                    continue
                nxt = a
                break
            if nxt is not None:
                stop, bounded = nxt, True
            elif self.finished:
                stop, bounded = self.upto, True
            else:                               # speech may start right after what is known
                stop, bounded = self.upto - self.preroll, False
            if stop <= cursor:
                return "wait", 0
            r = fed % self.align
            if r:                               # first finish the diarizer's current 80 ms frame
                return "feed", min(self.align - r, stop - cursor) if bounded else self.align - r
            n = (stop - cursor) // self.align * self.align
            need = self.align if cursor == self._skip_end else self.min_skip
            if n >= need:
                return "skip", n
            if bounded:
                return "feed", stop - cursor
            return "wait", 0

    def skipped(self, cursor: int, n: int) -> None:
        with self._lock:
            if cursor != self._skip_end:
                self.n_skip_runs += 1
            self._skip_end = cursor + n
            self.skipped_samples += n
