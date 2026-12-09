"""The fusion state machine: ASR words + diarizer frames -> Tentative / Commit / Relabel events.

Per stream:
1. ASR words that became stable wait in `pending` until the diarizer has covered them
   (word end + wait_after_word), or until max_wait passes (then: best guess, marked `guessed`).
2. Each ready word gets a speaker from the SpeakerTimeline (time-weighted overlap).
3. Anti-flicker: inside a continuous run of speech, a switch to another speaker is only accepted
   once the new speaker has held for `hysteresis` seconds; shorter blips are folded back.
4. Words are appended to the current caption line (segment). A line ends on an accepted speaker
   change, a pause > segment_gap, or when it gets too long. Every change to a line is published
   as a Commit "upsert" (same seg_id, more words); committed words never change text.
5. Lines committed with guessed speakers are re-checked once the diarizer catches up; if the
   majority speaker differs, a Relabel event is sent.
6. The local microphone stream skips 1-5: its words are committed immediately as the user.

"now" in this module is *audio time* (session seconds of the newest processed audio), so the same
logic works for live feeds and faster-than-real-time replays.
"""
from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from lcf.config import FusionCfg
from lcf.events import Activity, Commit, Relabel, Tentative, Word
from lcf.fusion.aligner import SessionLabels, SpeakerTimeline, WordSpeaker, speaker_label
from lcf.interfaces import AsrUpdate, AsrWord, DiarFrames

UNKNOWN = speaker_label(None)   # "SPEAKER_??"
MAX_SEGMENT_S = 10.0          # break long monologues into readable lines (at punctuation if possible)
GUESS_RECHECK_S = 60.0        # lines with guessed speakers stay correctable this long (audio time)
MAX_RECENT_SEGMENTS = 400
CAND_MIN_CONF = 0.7           # short end-of-run switches are accepted only if this confident...
CAND_MIN_S = 0.2              # ...and at least this long


@dataclass
class _Utt:
    words: list[AsrWord] = field(default_factory=list)
    n_queued: int = 0           # words handed to `pending`
    n_committed: int = 0        # words placed in a caption line
    final: bool = False
    last_tentative: str | None = None


@dataclass
class _PWord:
    w: AsrWord
    utt_id: str


@dataclass
class _Placed:
    pw: _PWord
    spk: str
    conf: float
    guessed: bool
    overlap: bool = False
    in_skip: bool = False       # the word overlaps audio the diarizer skipped (G2b gate)
    unknown: bool = False       # the diarizer skipped ahead over this word (safeguard): SPEAKER_??
    was_guessed: bool = False   # shown with a guessed speaker (stays True after a recheck)
    shares: tuple = ()          # every speaker's share of the evidence during the word
    unsure: bool = False        # below the sure-label cut-off: shown without a speaker (SPEAKER_??)


@dataclass
class _Segment:
    seg_id: str
    speaker: str
    words: list[_Placed] = field(default_factory=list)
    n_emitted: int = 0
    speaker_emitted: str | None = None
    closed: bool = False

    @property
    def t0(self) -> float:
        return self.words[0].pw.w.t0

    @property
    def t1(self) -> float:
        return self.words[-1].pw.w.t1


@dataclass
class _Cand:
    speaker: str
    items: list[_Placed] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.items[-1].pw.w.t1 - self.items[0].pw.w.t0

    @property
    def mean_conf(self) -> float:
        return sum(p.conf for p in self.items) / len(self.items)


class FusionStream:
    def __init__(self, stream_id: str, local: bool, cfg: FusionCfg, max_speakers: int,
                 emit: Callable[[object], None], seg_counter: itertools.count,
                 allow_guess: bool = True, labels: SessionLabels | None = None) -> None:
        self.stream_id = stream_id
        self.labels = labels or SessionLabels()     # speaker numbers unique across feeds
        self.local = local
        # live feeds can't wait forever for a slow diarizer, so after max_wait they guess (and fix
        # it later with Relabel). Faster-than-real-time replays wait instead: nothing is "late" there.
        self.allow_guess = allow_guess
        self.cfg = cfg
        self.emit = emit
        self._segc = seg_counter
        self.timeline = None if local else SpeakerTimeline(max_speakers)
        self.utts: dict[str, _Utt] = {}
        self.pending: deque[_PWord] = deque()
        self.cur: _Segment | None = None
        self.cand: _Cand | None = None
        self.recent: deque[_Segment] = deque()
        self.last_t1: float | None = None
        self.now = 0.0
        self.max_wait_ms = cfg.max_wait_ms      # the engine adapts this for live CPU-diarizer feeds
        self.skips: deque[tuple[float, float]] = deque(maxlen=2000)   # pauses the diarizer skipped
        self.jumps: deque[tuple[float, float]] = deque(maxlen=2000)   # audio it skipped ahead over
        # safeguard (G2b round 2, amendment 4): while `hold`, no word is guessed; `degraded` from the
        # first skip-ahead until the engine sees the diarizer keeping up again (recover)
        self.hold = False
        self.degraded = False
        self.backstop_s = 40.0                  # max_backlog_s + 30: a diarizer that stopped altogether
        self.paced = False                      # the engine sends the backlog (set_backlog) for this feed
        self.n_unknown = 0                      # words committed as SPEAKER_?? (skipped ahead)
        self.n_unsure = 0                       # words left without a speaker (below sure_share)
        self.n_label_withdrawn = 0              # lines shown with a label that later lost it
        # stats
        self.n_words_committed = 0
        self.n_guessed = 0
        self.n_relabels = 0
        self.n_flicker_suppressed = 0
        self.n_skip_overlap = 0                 # committed words overlapping a skipped pause
        self.skip_overlap_s = 0.0
        self.n_skip_guesses = 0                 # ...of which guessed

    # ---- inputs ---------------------------------------------------------------------------
    def on_asr(self, utt_id: str, upd: AsrUpdate, now: float) -> None:
        self.now = max(self.now, now)
        u = self.utts.setdefault(utt_id, _Utt())
        # committed text never changes: keep already-queued words, take the rest from the update
        u.words = u.words[:u.n_queued] + upd.words[u.n_queued:]
        n_stable = len(u.words) if upd.final else min(upd.n_stable, len(u.words))
        for w in u.words[u.n_queued:n_stable]:
            self.pending.append(_PWord(w, utt_id))
        u.n_queued = max(u.n_queued, n_stable)
        u.final = u.final or upd.final
        self.tick(now)

    def on_diar(self, frames: DiarFrames) -> None:
        if self.timeline is not None:
            self.timeline.add(frames)

    def on_skip(self, t0: float, t1: float, kind: str = "pause") -> None:
        """The diarizer skipped [t0, t1): a pause (gate) or, kind "behind", audio it was too far
        behind on (safeguard). Pause skips: words already placed there are counted now, later ones
        when placed (the gate should make this impossible; the count proves it). Behind skips: words
        there get SPEAKER_??, including any already shown with a guess."""
        if kind == "behind":
            self.jumps.append((t0, t1))
            self.hold = self.degraded = True
            for seg in list(self.recent) + ([self.cur] if self.cur else []):
                hit = [p for p in seg.words if not p.unknown and p.guessed and self._overlaps_jump(p.pw)]
                for p in hit:
                    self._make_unknown(p)
                if hit and seg.speaker_emitted is not None:
                    self._emit_commit(seg, force=True)
            if self.cand is not None:
                for p in self.cand.items:
                    if not p.unknown and p.guessed and self._overlaps_jump(p.pw):
                        self._make_unknown(p)
            return
        self.skips.append((t0, t1))
        segs = list(self.recent) + ([self.cur] if self.cur else [])
        items = [p for sg in segs for p in sg.words] + (self.cand.items if self.cand else [])
        for p in items:
            self._check_skip(p, [(t0, t1)])

    def set_backlog(self, backlog_ms: float) -> None:
        """Once a second from the engine (real-time feeds): start / release the hold. Between samples
        tick() starts the hold too, from its own view of the backlog (now - coverage)."""
        self.paced = True
        if backlog_ms > self.max_wait_ms:
            self.hold = True
        elif self.hold and not self.degraded and backlog_ms <= 0.8 * self.max_wait_ms and self.release_ok():
            self.hold = False

    def recover(self) -> None:
        """The diarizer keeps up again (engine: no skip-ahead for 60 s, backlog low for 30 s)."""
        self.degraded = False

    def release_ok(self) -> bool:
        """Every word waiting around the last cut is committed, none has waited past max_wait, and
        coverage has reached past the last cut up to the fusion horizon (now - max_wait)."""
        mw = self.max_wait_ms / 1000
        if any(self.now - pw.w.t1 >= mw for pw in self.pending):
            return False
        covered = self.timeline.covered_until if self.timeline is not None else self.now
        if self.jumps:
            last = max(b for _, b in self.jumps)
            if covered < last or any(pw.w.t0 < last for pw in self.pending):
                return False
        return covered >= self.now - mw

    def _overlaps_jump(self, pw: _PWord) -> bool:
        w0, w1 = pw.w.t0, pw.w.t1
        return any(a < w1 and b > w0 for a, b in self.jumps)

    def _make_unknown(self, p: _Placed) -> None:
        if p.guessed:
            p.guessed = False
        p.unknown, p.spk, p.conf = True, UNKNOWN, 0.0
        self.n_unknown += 1

    def on_cover(self, t: float) -> None:
        """Speaker evidence is complete up to t (a skipped pause, once the frames before it are out)."""
        if self.timeline is not None:
            self.timeline.covered_until = max(self.timeline.covered_until, t)

    def _check_skip(self, p: _Placed, skips) -> None:
        if p.in_skip:
            return
        w0, w1 = p.pw.w.t0, p.pw.w.t1
        ov = sum(max(0.0, min(w1, b) - max(w0, a)) for a, b in skips)
        if ov > 0:
            p.in_skip = True
            self.n_skip_overlap += 1
            self.skip_overlap_s += ov
            if p.guessed:
                self.n_skip_guesses += 1

    def on_activity(self, utt_id: str, state: str, t_speech: float) -> None:
        hint = self.cfg.local_speaker_name if self.local else None
        self.emit(Activity(stream_id=self.stream_id, utt_id=utt_id, state=state,  # type: ignore[arg-type]
                           t_speech=round(t_speech, 3), speaker_hint=hint))

    # ---- core -----------------------------------------------------------------------------
    def _ref_now(self) -> float:
        """Clock for timeouts: ASR audio time when live; the diarizer's progress otherwise."""
        if self.allow_guess or self.timeline is None:
            return self.now
        return min(self.now, self.timeline.covered_until + self.max_wait_ms / 1000)

    def tick(self, now: float) -> None:
        self.now = max(self.now, now)
        wait = self.cfg.wait_after_word_ms / 1000
        max_wait = self.max_wait_ms / 1000
        ref_now = self._ref_now()
        if self.paced and self.timeline is not None and self.now - self.timeline.covered_until > max_wait:
            self.hold = True                    # behind: no guess (released only by set_backlog)
        while self.pending:
            pw = self.pending[0]
            if self.local:
                self._place(pw, None, 1.0, guessed=False)
            else:
                covered = self.timeline.covered_until
                late = self.now - pw.w.t1
                if self.jumps and self._overlaps_jump(pw):
                    # skipped ahead: no speaker evidence exists for this word - never guess it
                    if covered >= pw.w.t1 or (self.allow_guess and late >= self.backstop_s):
                        self._place_unknown(pw)
                        self.pending.popleft()
                        continue
                    break
                if covered >= pw.w.t1 + wait or (covered >= pw.w.t1 and self._utt_done(pw.utt_id)):
                    ws = self.timeline.word_speaker(pw.w.t0, pw.w.t1)
                    self._place(pw, ws.speaker, ws.conf, guessed=False, overlap=ws.overlap, shares=ws.shares)
                elif self.allow_guess and not self.hold and late >= max_wait:
                    ws = self.timeline.word_speaker(pw.w.t0, pw.w.t1)
                    if covered >= pw.w.t1:          # evidence covers the whole word: not a guess
                        self._place(pw, ws.speaker, ws.conf, guessed=False, overlap=ws.overlap, shares=ws.shares)
                    else:
                        self._place(pw, ws.speaker, ws.conf * 0.5, guessed=True, overlap=ws.overlap,
                                    shares=ws.shares)
                elif self.allow_guess and self.hold and late >= self.backstop_s:
                    self._place_unknown(pw)             # the diarizer stopped: unknown, never a guess
                else:
                    break
            self.pending.popleft()
        if self.cand is not None:
            last = self.cand.items[-1].pw
            if ref_now - self.cand.items[0].pw.w.t1 >= max_wait or \
                    (self._utt_done(last.utt_id) and not self.pending):
                self._resolve_cand()
        self._check_relabels()
        self._publish()
        self._tentatives()

    def flush(self, now: float) -> None:
        """End of stream: commit everything with whatever evidence exists."""
        self.allow_guess = True
        self.now = max(self.now, now) + 1e6
        self.tick(self.now)
        if self.cand is not None:
            self._resolve_cand()
        self._close_cur()
        self._publish()
        self._tentatives()

    # ---- placement + anti-flicker ---------------------------------------------------------
    def _label(self, idx: int | None) -> str | None:
        if self.local:
            return self.cfg.local_speaker_name
        return None if idx is None else self.labels.label(self.stream_id, idx)

    @property
    def _sure_cut(self) -> float:
        """The sure-label cut-off for this stream (0 = off; never for the local microphone)."""
        return 0.0 if self.local else float(getattr(self.cfg, "sure_share", 0.0) or 0.0)

    def _is_sure(self, item: _Placed, spk: str) -> bool:
        cut = self._sure_cut
        if cut <= 0:
            return True
        return not item.guessed and spk != UNKNOWN and self._share(item, spk) >= cut

    def _share(self, item: _Placed, spk: str) -> float:
        """The share of the evidence that `spk` holds during this word."""
        idx = self.labels.index(self.stream_id, spk)
        if idx is None or idx >= len(item.shares):
            return 0.0
        return item.shares[idx]

    def _place(self, pw: _PWord, spk_idx: int | None, conf: float, guessed: bool,
               overlap: bool = False, shares: tuple = ()) -> None:
        spk = self._label(spk_idx)
        if spk is None:   # diarizer saw nobody: inherit the running speaker
            spk = (self.cand.speaker if self.cand else None) or (self.cur.speaker if self.cur else None) \
                or speaker_label(None)
            conf = min(conf, 0.3)
        if guessed:
            self.n_guessed += 1
        item = _Placed(pw, spk, conf, guessed, overlap, was_guessed=guessed, shares=tuple(shares))
        if self.skips:
            self._check_skip(item, [sk for sk in self.skips if sk[1] > pw.w.t0 and sk[0] < pw.w.t1])
        if not self._is_sure(item, spk):
            self._place_unsure(item)            # not sure who said it: its own line, no speaker
            return
        gap = pw.w.t0 - self.last_t1 if self.last_t1 is not None else float("inf")
        self.last_t1 = max(self.last_t1 or pw.w.t1, pw.w.t1)
        seg_gap = self.cfg.segment_gap_ms / 1000

        if self.cur is None or gap > seg_gap or self.cur.speaker == UNKNOWN:
            if self.cand is not None:
                self._resolve_cand()
            self._close_cur()
            self._open(spk, [item])
            return
        if spk == self.cur.speaker:
            if self.cand is not None:          # a blip: fold it back into the current speaker
                self._fold_cand()
            if self.cur is None or self.cur.speaker != spk:   # the blip became an unlabelled line
                self._close_cur()
                self._open(spk, [item])
                return
            self._append([item])
            self._maybe_split_long()
            return
        # a different speaker
        if self.cand is not None and self.cand.speaker != spk:
            self._fold_cand()
            if self.cur is None or self.cur.speaker == UNKNOWN:
                self._close_cur()
                self._open(spk, [item])
                return
        if self.cand is None:
            self.cand = _Cand(spk)
        self.cand.items.append(item)
        if self.cand.duration >= self.cfg.hysteresis_ms / 1000:
            self._switch_to_cand()

    def _place_unknown(self, pw: _PWord) -> None:
        """A word the diarizer skipped ahead over: its own SPEAKER_?? line, never folded into a
        neighbour's line by the anti-flicker logic."""
        item = _Placed(pw, UNKNOWN, 0.0, False, unknown=True)
        self.n_unknown += 1
        if self.cand is not None:
            self._resolve_cand()
        gap = pw.w.t0 - self.last_t1 if self.last_t1 is not None else float("inf")
        self.last_t1 = max(self.last_t1 or pw.w.t1, pw.w.t1)
        if self.cur is not None and self.cur.speaker == UNKNOWN and gap <= self.cfg.segment_gap_ms / 1000:
            self._append([item])
            self._maybe_split_long()
            return
        self._close_cur()
        self._open(UNKNOWN, [item])

    def _place_unsure(self, item: _Placed, resolve: bool = True) -> None:
        """A word whose speaker isn't sure: shown without one. Consecutive unsure words share a
        line; they never join a labelled line."""
        item.unsure, item.spk = True, UNKNOWN
        self.n_unsure += 1
        if resolve and self.cand is not None:
            self._resolve_cand()
        pw = item.pw
        gap = pw.w.t0 - self.last_t1 if self.last_t1 is not None else float("inf")
        self.last_t1 = max(self.last_t1 or pw.w.t1, pw.w.t1)
        if self.cur is not None and self.cur.speaker == UNKNOWN and gap <= self.cfg.segment_gap_ms / 1000:
            self._append([item])
            self._maybe_split_long()
            return
        self._close_cur()
        self._open(UNKNOWN, [item])

    def _fold_cand(self) -> None:
        """Fold a brief switch to another speaker back into the current line (anti-flicker) - only
        if those words are sure for the current speaker too; otherwise they become an unlabelled
        line of their own."""
        c, self.cand = self.cand, None
        if c is None:
            return
        self.n_flicker_suppressed += 1
        if self.cur is not None and all(self._is_sure(it, self.cur.speaker) for it in c.items):
            self._append(c.items, relabel_to=self.cur.speaker)
            return
        for it in c.items:
            self._place_unsure(it, resolve=False)

    def _resolve_cand(self) -> None:
        c = self.cand
        if c is None:
            return
        if c.duration >= self.cfg.hysteresis_ms / 1000 or \
                (c.duration >= CAND_MIN_S and c.mean_conf >= CAND_MIN_CONF) or self.cur is None:
            self._switch_to_cand()
        else:
            self._fold_cand()

    def _switch_to_cand(self) -> None:
        c = self.cand
        assert c is not None
        self.cand = None
        self._close_cur()
        self._open(c.speaker, c.items)

    def _open(self, spk: str, items: list[_Placed]) -> None:
        self.cur = _Segment(seg_id=f"{self.stream_id}-{next(self._segc)}", speaker=spk)
        self._append(items)

    def _append(self, items: list[_Placed], relabel_to: str | None = None) -> None:
        assert self.cur is not None
        for it in items:
            if relabel_to is not None:
                it.spk = relabel_to
            self.cur.words.append(it)
            u = self.utts.get(it.pw.utt_id)
            if u is not None:
                u.n_committed += 1
            self.n_words_committed += 1

    def _maybe_split_long(self) -> None:
        cur = self.cur
        if cur is None or len(cur.words) < 2:
            return
        dur = cur.t1 - cur.t0
        at_punct = cur.words[-1].pw.w.w[-1:] in ".?!,;:"
        if dur > MAX_SEGMENT_S and (at_punct or dur > 1.5 * MAX_SEGMENT_S):
            spk = cur.speaker
            self._close_cur()
            self.cur = _Segment(seg_id=f"{self.stream_id}-{next(self._segc)}", speaker=spk)

    def _close_cur(self) -> None:
        if self.cur is None:
            return
        if self.cur.words:
            self._emit_commit(self.cur, force=True, final=True)
            self.cur.closed = True
            self.recent.append(self.cur)
        self.cur = None
        # finished lines stay correctable for relabel_window_s; lines that still contain guessed
        # speakers stay until the diarizer has caught up with them (bounded in time and count)
        horizon = self.now - self.cfg.relabel_window_s
        guess_horizon = self.now - GUESS_RECHECK_S
        keep = [sg for sg in self.recent
                if sg.t1 >= horizon or (sg.t1 >= guess_horizon and any(p.guessed for p in sg.words))]
        self.recent = deque(keep[-MAX_RECENT_SEGMENTS:])

    # ---- relabel ------------------------------------------------------------------------
    def _check_relabels(self) -> None:
        if self.local or self.timeline is None:
            return
        segs = list(self.recent) + ([self.cur] if self.cur and self.cur.words else [])
        for seg in segs:
            if seg.speaker == UNKNOWN:                 # unlabelled lines stay unlabelled
                continue
            todo = [p for p in seg.words if p.guessed and self.timeline.covered_until >= p.pw.w.t1]
            if not todo:
                continue
            for p in todo:
                ws: WordSpeaker = self.timeline.word_speaker(p.pw.w.t0, p.pw.w.t1)
                p.guessed = False
                if ws.speaker is not None:
                    p.spk, p.conf, p.shares = self._label(ws.speaker), ws.conf, tuple(ws.shares)
            if any(p.guessed for p in seg.words):
                continue
            weight: dict[str, float] = {}
            for p in seg.words:
                if p.unknown:
                    continue
                weight[p.spk] = weight.get(p.spk, 0.0) + (p.pw.w.t1 - p.pw.w.t0) * max(p.conf, 0.05)
            if not weight:
                continue
            majority = max(weight, key=weight.get)
            if majority != seg.speaker and weight[majority] > 0.6 * sum(weight.values()):
                old = seg.speaker
                seg.speaker = majority
                for p in seg.words:
                    if not p.unknown:
                        p.spk = majority
                self.n_relabels += 1
                if seg.speaker_emitted is not None:
                    seg.speaker_emitted = majority
                    self.emit(Relabel(seg_ids=[seg.seg_id], old_speaker=old, new_speaker=majority))

    # ---- output -------------------------------------------------------------------------
    def _emit_commit(self, seg: _Segment, force: bool = False, final: bool = False) -> None:
        if len(seg.words) == seg.n_emitted and seg.speaker_emitted == seg.speaker and not force:
            return
        if seg.speaker != UNKNOWN and self._sure_cut > 0 and \
                not all(p.unknown or self._is_sure(p, seg.speaker) for p in seg.words):
            # a relabel left a word below the cut-off in a labelled line: the line loses its label
            if seg.speaker_emitted not in (None, UNKNOWN):
                self.n_label_withdrawn += 1
            seg.speaker = UNKNOWN
            for p in seg.words:
                if not p.unknown and not p.unsure:
                    p.unsure, p.spk = True, UNKNOWN
                    self.n_unsure += 1
        seg.n_emitted = len(seg.words)
        seg.speaker_emitted = seg.speaker
        confs = [p.conf for p in seg.words]
        sure_on = self._sure_cut > 0
        self.emit(Commit(
            stream_id=self.stream_id, seg_id=seg.seg_id, speaker=seg.speaker,
            speaker_conf=round(sum(confs) / len(confs), 3),
            text=" ".join(p.pw.w.w for p in seg.words),
            words=[Word(w=p.pw.w.w, t0=round(p.pw.w.t0, 3), t1=round(p.pw.w.t1, 3),
                        speaker=UNKNOWN if (p.unknown or p.unsure) else seg.speaker,
                        guessed=p.was_guessed, unknown=p.unknown,
                        share=self._word_share(p, seg.speaker),
                        unsure=(p.unsure or None) if sure_on else None) for p in seg.words],
            t0=round(seg.t0, 3), t1=round(seg.t1, 3), utt_id=seg.words[-1].pw.utt_id,
            final=True if final else None,
        ))

    def _word_share(self, p: _Placed, spk: str) -> float | None:
        """Recorded so runs can be re-scored at other cut-offs: the shown speaker's share, or the
        top share for a word shown without a speaker."""
        if self.local or not p.shares:
            return None
        return round(self._share(p, spk) if spk != UNKNOWN else max(p.shares), 3)

    def _publish(self) -> None:
        if self.cur is not None and self.cur.words:
            self._emit_commit(self.cur)

    def _tentatives(self) -> None:
        done = []
        for utt_id, u in self.utts.items():
            text = " ".join(w.w for w in u.words[u.n_committed:])
            if text != u.last_tentative and not (u.last_tentative is None and not text):
                u.last_tentative = text
                tail = u.words[u.n_committed:]
                self.emit(Tentative(stream_id=self.stream_id, utt_id=utt_id, text=text,
                                    words=[Word(w=w.w, t0=round(w.t0, 3), t1=round(w.t1, 3)) for w in tail]))
            if u.final and u.n_committed >= len(u.words):
                done.append(utt_id)
        for k in done:
            del self.utts[k]

    def _utt_done(self, utt_id: str) -> bool:
        u = self.utts.get(utt_id)
        return u is None or u.final


class Fusion:
    """Routes per-stream inputs and stamps every outgoing event with seq + t_emit."""

    def __init__(self, cfg: FusionCfg, max_speakers: int, sink: Callable[[object], None],
                 clock: Callable[[], float]) -> None:
        self.cfg = cfg
        self.max_speakers = max_speakers
        self.labels = SessionLabels()          # speaker numbers: never shared between feeds
        self.sink = sink
        self.clock = clock
        self.streams: dict[str, FusionStream] = {}
        self._seq = itertools.count(1)
        self._segc = itertools.count(1)

    def _emit(self, ev) -> None:
        ev.seq = next(self._seq)
        ev.t_emit = round(self.clock(), 4)
        self.sink(ev)

    def stream(self, stream_id: str, local: bool = False, allow_guess: bool = True) -> FusionStream:
        s = self.streams.get(stream_id)
        if s is None:
            s = self.streams[stream_id] = FusionStream(stream_id, local, self.cfg, self.max_speakers,
                                                       self._emit, self._segc, allow_guess, self.labels)
        return s

    def on_asr(self, stream_id: str, utt_id: str, upd: AsrUpdate, now: float, local: bool = False) -> None:
        self.stream(stream_id, local).on_asr(utt_id, upd, now)

    def on_diar(self, stream_id: str, frames: DiarFrames) -> None:
        self.stream(stream_id).on_diar(frames)

    def on_skip(self, stream_id: str, t0: float, t1: float, kind: str = "pause") -> None:
        if stream_id in self.streams:
            self.streams[stream_id].on_skip(t0, t1, kind)

    def on_cover(self, stream_id: str, t: float) -> None:
        if stream_id in self.streams:
            self.streams[stream_id].on_cover(t)

    def on_activity(self, stream_id: str, utt_id: str, state: str, t_speech: float,
                    local: bool = False) -> None:
        self.stream(stream_id, local).on_activity(utt_id, state, t_speech)

    def tick(self, stream_id: str, now: float) -> None:
        if stream_id in self.streams:
            self.streams[stream_id].tick(now)

    def flush(self, now: float) -> None:
        for s in self.streams.values():
            s.flush(now)

    def close_stream(self, stream_id: str, now: float) -> None:
        """A feed was detached: commit what it has and forget it (bounded memory over many switches)."""
        s = self.streams.pop(stream_id, None)
        if s is not None:
            s.flush(now)
        self.labels.retire(stream_id)
