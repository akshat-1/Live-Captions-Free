"""Name speakers and recognise them again (Milestone 4).

For each stream, every diarizer label (SPEAKER_01, ...) is a *cluster*. The identifier collects the
cluster's **clean** speech - committed words where that speaker clearly talks and nobody else does
(spec: never learn from overlapped speech) - and turns it into voice fingerprints:

* after `first_decision_s` (3 s) of clean speech: first fingerprint -> compare with saved voices;
  a saved voice is accepted only above `threshold` and `margin` ahead of the runner-up
  (conservative: an unknown voice stays "Speaker N");
* then every `update_every_s` (6 s) more: refine the cluster's fingerprint and re-check;
* when the user names a label (click on the pill), that cluster's voice is saved under the name
  (or added to an existing person with that name) and always wins over automatic matches;
* saved voices learn only from confident, clean speech (bounded running mean).

All work happens on one worker thread; the engine only enqueues events. Names are published as
`SpeakerNames` events; captions keep their SPEAKER_xx labels.
"""
from __future__ import annotations

import collections
import logging
import queue
import threading
from dataclasses import dataclass, field

import numpy as np

from lcf.events import Commit, SpeakerName, SpeakerNames
from lcf.fusion.aligner import SpeakerTimeline, speaker_label

log = logging.getLogger(__name__)
SR = 16000
MAX_EMBED_S = 12.0
UNKNOWN = "SPEAKER_??"                      # a line shown without a speaker


@dataclass
class Cluster:
    label: str
    pieces: list[np.ndarray] = field(default_factory=list)
    pending_s: float = 0.0
    clean_s: float = 0.0
    centroid: np.ndarray | None = None       # mean of this session's fingerprints (unit)
    n_emb: int = 0
    profile_id: str | None = None
    score: float = 0.0
    manual: bool = False
    best: tuple | None = None                # (closest saved voice, similarity, runner-up) for reports
    misses: int = 0                          # recent fingerprints in a row that don't fit the name
    # safeguard (G2b round 2, amendment 4): after the diarizer skipped ahead the label may be anyone.
    # `strict`: no saved name until the recovery rule passes on speech after the last skip
    strict: bool = False
    held: str | None = None                  # the user-given name's voice, waiting for a match
    fresh: list = field(default_factory=list)  # fingerprints of separate speech since the last skip
    fresh_s: float = 0.0                     # clean speech since the last skip (s)


@dataclass
class _NewVoice:
    """A voice that sounds like none of the diarizer's labels (the speaker model tracks only a few)."""
    key: int
    centroid: np.ndarray
    n: int = 1
    label: str | None = None                 # given when a second line confirms it


@dataclass
class _Stream:
    timeline: SpeakerTimeline
    clusters: dict[str, Cluster] = field(default_factory=dict)
    seg_done: dict[str, float] = field(default_factory=dict)   # seg_id -> words processed up to t1
    waiting: list = field(default_factory=list)                # commits the diarizer hasn't covered yet
    verify_waiting: list = field(default_factory=list)         # lines to voice-check, waiting for frames
    doubt: set = field(default_factory=set)                    # labels whose last voice check failed
    new_voices: list = field(default_factory=list)             # voices unlike every label: [_NewVoice]
    # degraded_diarization (G2b round 2, amendment 4): from the first skip-ahead until the engine
    # reports the diarizer keeping up again; no automatic names meanwhile
    degraded: bool = False
    cut: float = float("-inf")                # end of the last skipped span (session s)
    versioned: bool = False                   # names carry valid_from since the first skip-ahead
    now: float = 0.0                          # newest committed speech seen (session s)


def label_index(label: str) -> int | None:
    if label.startswith("SPEAKER_") and label[8:].isdigit():
        return int(label[8:]) - 1
    return None


class SpeakerIdentifier:
    def __init__(self, cfg, embedder, store, get_audio, emit, max_speakers: int = 4,
                 cpus: list[int] | None = None, labels=None, on_verdict=None, vcfg=None) -> None:
        self.cfg, self.emb, self.store = cfg, embedder, store
        from lcf.config import FusionCfg
        self.vcfg = vcfg or FusionCfg()          # voice-check settings ([fusion] voice_*)
        self.on_verdict = on_verdict
        self.n_voice_checked = self.n_voice_rejected = self.n_new_voices = 0
        self.voice_rejects: collections.Counter = collections.Counter()  # why line speech wasn't clean enough to check
        # labels -> the feed's diarizer index (fusion's SessionLabels: numbers are unique across
        # feeds, so SPEAKER_05 may be index 0 of a second feed). None: SPEAKER_0n = index n-1
        self.labels = labels
        self.cpus = cpus                     # G2b experiment: pin this thread (None = not pinned)
        self.get_audio, self.emit = get_audio, emit
        self.max_speakers = max_speakers
        self.streams: dict[str, _Stream] = {}
        self.closed: dict[str, _Stream] = {}           # recently ended streams (reports only)
        self.last: dict[str, SpeakerNames] = {}           # latest names per stream (for new clients)
        self.n_embeddings = 0
        self.history: list[dict] = []                     # recognitions, for reports (bounded)
        self.rejects: collections.Counter = collections.Counter()   # why speech wasn't used
        self._q: queue.Queue = queue.Queue(maxsize=4000)
        self._t = threading.Thread(target=self._run, name="speakers", daemon=True)
        self._t.start()

    # ---- engine side (any thread, never blocks long) -------------------------------------------
    def on_diar(self, sid: str, frames) -> None:
        self._put(("diar", sid, frames))

    def on_commit(self, ev: Commit) -> None:
        if label_index(ev.speaker) is not None:
            self._put(("commit", ev))

    def on_skip_ahead(self, sid: str, t0: float = 0.0, t1: float = 0.0) -> None:
        """The diarizer skipped [t0, t1) on this stream: its labels may now belong to other people."""
        self._put(("skip_ahead", sid, t0, t1))

    def on_recovered(self, sid: str) -> None:
        """The engine sees the diarizer keeping up again (no skip-ahead for 60 s, backlog low 30 s)."""
        self._put(("recovered", sid))

    RECOVER_CLEAN_S = 10.0                   # clean speech of a label since the last skip
    RECOVER_AGREE = 2                        # fingerprints that agree on the same saved voice

    def forget_stream(self, sid: str) -> None:
        self._put(("drop", sid))

    def name(self, sid: str, label: str, name: str, timeout: float = 5.0) -> dict:
        """Name (or, with an empty name, un-name) a label on a stream; returns the result."""
        done: dict = {}
        ev = threading.Event()
        self._q.put(("name", sid, label, name, done, ev))
        if not ev.wait(timeout):
            raise TimeoutError("speaker naming timed out")
        if "error" in done:
            raise ValueError(done["error"])
        return done

    def flush(self, timeout: float = 10.0, final: bool = False) -> None:
        """Wait until everything queued so far has been processed (tests, shutdown). final: the
        streams have ended - lines still waiting for a voice check are decided now."""
        ev = threading.Event()
        self._q.put(("sync", ev, final))
        ev.wait(timeout)

    def stop(self) -> None:
        self._q.put(None)
        self._t.join(timeout=5)

    def _put(self, item) -> None:
        try:
            self._q.put_nowait(item)
        except queue.Full:
            log.warning("speaker identifier is behind; dropping %s", item[0])

    # ---- worker -----------------------------------------------------------------------------
    def _run(self) -> None:
        if self.cpus:
            from lcf import cpu_topology
            cpu_topology.set_affinity(self.cpus)
        while True:
            item = self._q.get()
            if item is None:
                return
            try:
                kind = item[0]
                if kind == "diar":
                    st = self._stream(item[1])
                    st.timeline.add(item[2])
                    if st.waiting:                         # retry lines that came before their frames
                        ready = [c for c in st.waiting if c.t1 <= st.timeline.covered_until]
                        st.waiting = [c for c in st.waiting if c.t1 > st.timeline.covered_until]
                        for c in ready:
                            self._commit(c)
                    if st.verify_waiting:
                        self._verify_ready(st)
                elif kind == "commit":
                    self._commit(item[1])
                elif kind == "verify":
                    self._verify(item[1], item[2])
                elif kind == "name":
                    _, sid, label, name, done, ev = item
                    try:
                        done.update(self._name(sid, label, name))
                    except Exception as e:      # report to the caller, keep running
                        done["error"] = str(e)
                    ev.set()
                elif kind == "skip_ahead":
                    self._withdraw(*item[1:])
                elif kind == "recovered":
                    st = self.streams.get(item[1])
                    if st is not None and st.degraded:
                        st.degraded = False
                        log.info("[%s] diarizer keeps up again: saved names may come back", item[1])
                        for cl in list(st.clusters.values()):
                            if cl.strict:
                                self._recover(item[1], cl)
                elif kind == "drop":
                    if item[1] in self.streams:
                        self._verify_ready(self.streams[item[1]], everything=True)
                    st = self.streams.pop(item[1], None)
                    if st is not None:                    # kept briefly for reports (bench)
                        self.closed[item[1]] = st
                        while len(self.closed) > 4:
                            self.closed.pop(next(iter(self.closed)))
                    self.last.pop(item[1], None)
                elif kind == "sync":
                    if len(item) > 2 and item[2]:          # final flush: decide every waiting line
                        for st in self.streams.values():
                            self._verify_ready(st, everything=True)
                    item[1].set()
            except Exception:
                log.exception("speaker identifier failed on %s", item[0])

    def _stream(self, sid: str) -> _Stream:
        st = self.streams.get(sid)
        if st is None:
            st = self.streams[sid] = _Stream(SpeakerTimeline(self.max_speakers, keep_s=300.0))   # ~15 KB; ASR may lag far behind at max replay speed
        return st

    def _commit(self, ev: Commit, get_audio=None) -> None:
        st = self._stream(ev.stream_id)
        if ev.t1 > st.timeline.covered_until:
            # the line was committed before the diarizer covered it (it is behind, e.g. on a busy
            # CPU): wait for its frames instead of throwing the speech away
            st.waiting.append(ev)
            if len(st.waiting) > 200:
                st.waiting.pop(0)
                self.rejects["waited_too_long"] += 1
            return
        done = st.seg_done.get(ev.seg_id, float("-inf"))
        words = [w for w in ev.words if w.t0 >= done - 1e-6]
        if not words:
            return
        st.seg_done[ev.seg_id] = words[-1].t1
        if len(st.seg_done) > 500:                       # bounded
            for k in list(st.seg_done)[:250]:
                st.seg_done.pop(k)
        st.now = max(st.now, ev.t1)
        if st.versioned:                                 # speech from before the last cut: not this label's
            words = [w for w in words if w.t0 >= st.cut]
            if not words:
                return
        cl = st.clusters.get(ev.speaker)
        if cl is None:                                   # a label first heard after a skip: strict too
            cl = st.clusters[ev.speaker] = Cluster(ev.speaker, strict=st.versioned)
        idx = self._index(ev.stream_id, ev.speaker)
        if idx is None:
            return
        for audio in self._clean_pieces(st, ev.stream_id, words, idx, get_audio=get_audio):
            self.rejects["used"] += 1
            cl.pieces.append(audio)
            cl.pending_s += audio.size / SR
            cl.clean_s += audio.size / SR
            cl.fresh_s += audio.size / SR
        need = self.cfg.first_decision_s if cl.n_emb == 0 else self.cfg.update_every_s
        if cl.pending_s >= need:
            x = np.concatenate(cl.pieces)[-int(MAX_EMBED_S * SR):]
            cl.pieces, cl.pending_s = [], 0.0
            e = self.emb.embed(x)
            self.n_embeddings += 1
            if st.versioned and self._fails_bar(cl, e):
                # amendment 5: after a skip-ahead, a shown automatic name must keep passing the full
                # bar on every new fingerprint; at the first miss it goes, and the label goes back
                # to the recovery rule
                log.info("[%s] %s: newest voice sample doesn't clearly match %s: name dropped", ev.stream_id,
                         cl.label, self.store.get(cl.profile_id).name if cl.profile_id else "?")
                cl.profile_id, cl.score, cl.misses = None, 0.0, 0
                cl.strict, cl.fresh, cl.fresh_s = True, [], 0.0     # count again from here (e is added below)
                self.n_bar_drops = getattr(self, "n_bar_drops", 0) + 1
                self.history.append({"stream": ev.stream_id, "label": cl.label, "name": None, "score": 0.0,
                                     "clean_s": round(cl.clean_s, 2), "n_emb": cl.n_emb, "bar_miss": True})
                self._publish(ev.stream_id)
            elif self._drifted(cl, e):
                # the diarizer reused this label for someone else: forget the old voice and name,
                # and judge the label again from what it sounds like now
                log.info("[%s] %s no longer sounds like %s: name dropped", ev.stream_id, cl.label,
                         self.store.get(cl.profile_id).name if cl.profile_id else "?")
                cl.profile_id, cl.score, cl.centroid, cl.n_emb, cl.misses = None, 0.0, None, 0, 0
                self.history.append({"stream": ev.stream_id, "label": cl.label, "name": None,
                                     "score": 0.0, "clean_s": round(cl.clean_s, 2), "n_emb": 0})
                self._publish(ev.stream_id)
            c = e if cl.centroid is None else cl.centroid * cl.n_emb + e
            cl.centroid = c / max(float(np.linalg.norm(c)), 1e-9)
            cl.n_emb += 1
            if cl.strict:
                cl.fresh.append(e)
            else:
                self._decide(ev.stream_id, cl, e)
        if cl.strict and not st.degraded:
            self._recover(ev.stream_id, cl)

    def _index(self, sid: str, label: str) -> int | None:
        if self.labels is not None:
            return self.labels.index(sid, label)
        return label_index(label)

    def _clean_pieces(self, st: _Stream, sid: str, words, idx: int, count: bool = True,
                      get_audio=None) -> list:
        """Audio of the clean speech in these words: spans (small gaps inside a sentence merged)
        where this label clearly talks and nobody else does (never learn from overlapped speech)."""
        spans = self._spans(words)
        out = []

        def reject(why: str) -> None:
            if count:
                self.rejects[why] += 1
            else:
                self.voice_rejects[why] += 1
        for t0, t1 in spans:
            if t1 - t0 < self.cfg.min_piece_s:
                reject("too_short")
                continue
            sc, covered = st.timeline.scores(t0, t1)
            if covered < 0.8 * (t1 - t0):
                reject("no_diar_frames")
                continue
            if idx >= sc.shape[0] or sc[idx] < 0.5:
                reject("speaker_not_clear")
                continue
            others = np.delete(sc, idx)
            if others.size and others.max() >= self.cfg.clean_other_max:
                reject("overlap")
                continue
            audio = (get_audio or self.get_audio)(sid, t0, t1)
            if audio is None or audio.size < int(self.cfg.min_piece_s * SR):
                reject("audio_gone")
                continue
            out.append(audio)
        return out

    # ---- voice check (sure-labels gate, switch b) ----------------------------------------------
    def verify(self, ev: Commit, audio=None) -> None:
        """A finished labelled line: does its voice match its label's voice best? The answer goes
        to `on_verdict(ev, ok, info)`; only lines that pass are learnt from. audio: (t0, samples)
        of the line, copied when it ended (the stream's buffer may have moved on by the check)."""
        self._put(("verify", ev, audio))

    def _verify(self, ev: Commit, audio=None, force: bool = False) -> None:
        st = self._stream(ev.stream_id)
        if ev.t1 > st.timeline.covered_until and not force:
            st.verify_waiting.append((ev, audio))         # its diarizer frames haven't arrived yet
            return
        get_audio = None
        if audio is not None:
            a0, x = audio

            def get_audio(_sid, t0, t1, a0=a0, x=x):
                i, j = int(round((t0 - a0) * SR)), int(round((t1 - a0) * SR))
                return x[i:j] if 0 <= i < j <= x.size + int(0.05 * SR) else None
        if ev.speaker == UNKNOWN:
            return self._verify_unlabelled(st, ev, get_audio, force)
        v = self.vcfg
        info: dict = {"checked": False, "clean_s": 0.0}
        ok = True
        new_voice = False
        idx = self._index(ev.stream_id, ev.speaker)
        words = [w for w in ev.words if not (st.versioned and w.t0 < st.cut)]
        if idx is not None and words and not force:
            pieces = self._clean_pieces(st, ev.stream_id, words, idx, count=False, get_audio=get_audio)
            clean_s = sum(p.size for p in pieces) / SR
            info["clean_s"] = round(clean_s, 2)
            own = st.clusters.get(ev.speaker)
            if clean_s >= v.voice_min_line_s and own is not None and own.centroid is not None \
                    and own.clean_s >= v.voice_min_label_s:
                e = self.emb.embed(np.concatenate(pieces)[-int(MAX_EMBED_S * SR):])
                self.n_embeddings += 1
                s_own = float(np.dot(own.centroid, e))
                others = [float(np.dot(c.centroid, e)) for c in st.clusters.values()
                          if c is not own and c.centroid is not None and c.clean_s >= v.voice_min_label_s]
                s_next = max(others, default=-1.0)
                ok = s_own >= v.voice_min and s_own - s_next >= v.voice_margin
                info.update(checked=True, own=round(s_own, 3), next=round(s_next, 3), ok=ok)
                self.n_voice_checked += 1
                self.n_voice_rejected += int(not ok)
                if v.new_voices == "on" and max(s_own, s_next) < v.new_voice_max:
                    new_voice = True                      # sounds like none of the labels
                    lab = self._new_voice(st, ev.stream_id, e)
                    info.update(new_voice=True, new_label=lab)
                    ok = lab is not None
                if v.voice_doubt == "on":
                    if ok and not new_voice:
                        st.doubt.discard(ev.speaker)
                    else:
                        st.doubt.add(ev.speaker)
        if not info["checked"] and v.voice_doubt == "on" and ev.speaker in st.doubt:
            ok = False                                    # can't check it, and its label is in doubt
            info["doubt"] = True
        if ok and not new_voice:
            self._commit(ev, get_audio=get_audio)         # learn (and name) from lines that pass
        if self.on_verdict is not None:
            self.on_verdict(ev, ok, info)

    def _verify_unlabelled(self, st: _Stream, ev: Commit, get_audio, force: bool) -> None:
        """(e) A line the cut-off left unlabelled: a new voice? Fingerprints single-voice speech
        (diarizer activity summed over its numbers <= 1.3, largest >= 0.4: one person, possibly
        spread over two numbers). Only ever gives a new-voice label."""
        v = self.vcfg
        info: dict = {"checked": False, "clean_s": 0.0, "unlabelled": True}
        lab = None
        known = [c for c in st.clusters.values() if c.centroid is not None]
        words = [w for w in ev.words if not (st.versioned and w.t0 < st.cut)]
        if not force and words and sum(c.clean_s >= v.voice_min_label_s for c in known) >= 2:
            pieces = []
            for t0, t1 in self._spans(words):
                if t1 - t0 < self.cfg.min_piece_s:
                    continue
                sc, covered = st.timeline.scores(t0, t1)
                if covered < 0.8 * (t1 - t0) or sc.sum() > 1.3 or sc.max() < 0.4:
                    continue
                x = (get_audio or self.get_audio)(ev.stream_id, t0, t1)
                if x is not None and x.size >= int(self.cfg.min_piece_s * SR):
                    pieces.append(x)
            clean_s = sum(p.size for p in pieces) / SR
            info["clean_s"] = round(clean_s, 2)
            if clean_s >= v.voice_min_line_s:
                e = self.emb.embed(np.concatenate(pieces)[-int(MAX_EMBED_S * SR):])
                self.n_embeddings += 1
                best = max(float(np.dot(c.centroid, e)) for c in known)
                info.update(checked=True, next=round(best, 3))
                if best < v.new_voice_max:
                    lab = self._new_voice(st, ev.stream_id, e)
                    info.update(new_voice=True, new_label=lab)
        if self.on_verdict is not None:
            self.on_verdict(ev, lab is not None, info)

    @staticmethod
    def _spans(words) -> list:
        """Words merged into spans (gaps up to 0.3 s inside a sentence)."""
        spans, cur = [], [words[0].t0, words[0].t1]
        for w in words[1:]:
            if w.t0 - cur[1] <= 0.3:
                cur[1] = w.t1
            else:
                spans.append(cur)
                cur = [w.t0, w.t1]
        spans.append(cur)
        return spans

    def _new_voice(self, st: _Stream, sid: str, e: np.ndarray) -> str | None:
        """A line unlike every label voice: its own label if it matches a confirmed new voice
        (or confirms a candidate); None while it is only a candidate or matches two."""
        v = self.vcfg
        sims = [float(np.dot(x.centroid, e)) for x in st.new_voices]
        if sims:
            i = int(np.argmax(sims))
            s1 = sims[i]
            s2 = max((s for j, s in enumerate(sims) if j != i), default=-1.0)
            if s1 >= v.voice_min:
                if s1 - s2 < v.voice_margin:
                    return None                           # sounds like two of them: unsure
                x = st.new_voices[i]
                w = min(x.n, self.cfg.max_profile_weight)
                c = x.centroid * w + e
                x.centroid, x.n = c / (np.linalg.norm(c) or 1.0), x.n + 1
                if x.label is None:                       # confirmed by a second line
                    x.label = self.labels.label(sid, 1000 + x.key) if self.labels is not None \
                        else speaker_label(self.max_speakers + x.key)
                    self.n_new_voices += 1
                return x.label
        st.new_voices.append(_NewVoice(len(st.new_voices), e))
        return None

    def _verify_ready(self, st: _Stream, everything: bool = False) -> None:
        ready, keep = [], []
        for c in st.verify_waiting:
            (ready if everything or c[0].t1 <= st.timeline.covered_until else keep).append(c)
        st.verify_waiting = keep
        for c, audio in ready:
            # no frames will come (stream ended): judged by the word cut-off alone, unchecked
            self._verify(c, audio, force=everything and c.t1 > st.timeline.covered_until)

    def _withdraw(self, sid: str, t0: float = 0.0, t1: float = 0.0) -> None:
        st = self._stream(sid)
        named = False
        for cl in st.clusters.values():
            named = named or cl.profile_id is not None
            if cl.manual and cl.profile_id:
                cl.held = cl.profile_id
            cl.profile_id, cl.score, cl.manual = None, 0.0, False
            cl.pieces, cl.pending_s, cl.centroid, cl.n_emb, cl.misses = [], 0.0, None, 0, 0
            cl.strict, cl.fresh, cl.fresh_s = True, [], 0.0
        st.waiting = []                                   # lines from before the skip: not evidence
        st.degraded, st.versioned = True, True
        st.cut = max(st.cut, t1)

        self.n_withdrawals = getattr(self, "n_withdrawals", 0) + 1
        self.history.append({"stream": sid, "label": "*", "name": None, "score": 0.0, "clean_s": 0.0,
                             "n_emb": 0, "withdrawn": True})
        del self.history[:-200]
        if named:
            log.info("[%s] diarizer skipped ahead: speaker names withdrawn until voices match again", sid)
        self._publish(sid, valid_from=t0)                 # lines from the skipped span on: no names

    def _recover(self, sid: str, cl: Cluster) -> None:
        """degraded_diarization is over for the stream; a label gets a saved name back only when, on
        speech since the last skip: >= 10 s clean, >= 2 fingerprints of separate speech each have the
        same saved voice as best match at the full bar (early_threshold, margin), none matches
        someone else at that bar, and the label's combined fingerprint passes the same bar."""
        st = self.streams[sid]
        if st.degraded or not cl.strict or cl.fresh_s < self.RECOVER_CLEAN_S or len(cl.fresh) < self.RECOVER_AGREE:
            return
        thr, margin = self.cfg.early_threshold, self.cfg.margin
        taken = {c.profile_id for c in st.clusters.values() if c is not cl and c.profile_id}
        votes = []
        for e in cl.fresh:
            best, s1, s2 = self.store.match(e)
            if best is not None and s1 >= thr and s1 - max(s2, -1.0) >= margin:
                votes.append(best.profile_id)
        if not votes or len(set(votes)) > 1 or len(votes) < self.RECOVER_AGREE:
            cl.best = (None, 0.0, 0.0)
            return
        pid = votes[0]
        c = np.mean(np.stack(cl.fresh), axis=0)
        c = c / max(float(np.linalg.norm(c)), 1e-9)
        best, s1, s2 = self.store.match(c)
        cl.best = (best.name if best else None, round(s1, 3), round(s2, 3))
        if best is None or best.profile_id != pid or s1 < thr or s1 - max(s2, -1.0) < margin or pid in taken:
            return
        cl.profile_id, cl.score, cl.strict = pid, s1, False
        cl.manual = cl.held == pid                        # the user's own name comes back as theirs
        cl.held = None
        self.history.append({"stream": sid, "label": cl.label, "name": best.name, "score": round(s1, 3),
                             "clean_s": round(cl.fresh_s, 2), "n_emb": len(cl.fresh), "recovered": True})
        del self.history[:-200]
        log.info("[%s] %s recognised as %s again (%d fingerprints agree, %.1f s clean speech since the skip)",
                 sid, cl.label, best.name, len(votes), cl.fresh_s)
        self._publish(sid)

    def _fails_bar(self, cl: Cluster, e: np.ndarray) -> bool:
        """A shown automatic name whose newest fingerprint is not clearly that saved voice (best match,
        >= early_threshold, margin ahead of the runner-up)."""
        if cl.manual or not cl.profile_id or cl.strict:
            return False
        best, s1, s2 = self.store.match(e)
        return not (best is not None and best.profile_id == cl.profile_id and s1 >= self.cfg.early_threshold
                    and s1 - max(s2, -1.0) >= self.cfg.margin)

    DRIFT_MISSES = 2                                   # ~12 s of someone else's clean speech

    def _drifted(self, cl: Cluster, e: np.ndarray) -> bool:
        """An automatic name whose label now carries a different voice (checked on the newest
        fingerprint only: the label's running mean would hide the change for minutes)."""
        if cl.manual or not cl.profile_id:
            cl.misses = 0
            return False
        p = self.store.get(cl.profile_id)
        if p is None or p.centroid is None:
            return False
        if float(np.dot(p.centroid, e)) < self.cfg.threshold - 0.1:
            cl.misses += 1
        else:
            cl.misses = 0
        return cl.misses >= self.DRIFT_MISSES

    def _decide(self, sid: str, cl: Cluster, e: np.ndarray) -> None:
        # the very first fingerprint (2 s of speech) must clear a stricter bar than later ones
        thr = self.cfg.early_threshold if cl.n_emb <= 1 else self.cfg.threshold
        margin = self.cfg.margin
        if cl.manual and cl.profile_id:
            p = self.store.get(cl.profile_id)
            # learn the named voice - unless the diarizer label clearly drifted to someone else
            if p is not None and (p.centroid is None or float(np.dot(p.centroid, e)) >= thr - 0.1):
                self.store.update(cl.profile_id, e)
            return
        st = self.streams[sid]
        taken = {c.profile_id: c for c in st.clusters.values() if c is not cl and c.profile_id}
        best, s1, s2 = self.store.match(cl.centroid)
        if best is not None and best.profile_id in taken:
            other = taken[best.profile_id]
            if other.manual or other.score >= s1:     # someone else already is this person
                best, s1, s2 = self.store.match(cl.centroid, exclude=set(taken))
            else:                                      # we are the better match: take it over
                other.profile_id, other.score = None, 0.0
        cl.best = (best.name if best else None, round(s1, 3), round(s2, 3))
        old = (cl.profile_id, round(cl.score, 2))
        if best is not None and s1 >= thr and s1 - max(s2, -1.0) >= margin:
            cl.profile_id, cl.score = best.profile_id, s1
            if float(np.dot(best.centroid, e)) >= thr + 0.1:   # confident: let the voice adapt
                self.store.update(best.profile_id, e)
        elif cl.profile_id and s1 < self.cfg.threshold - 0.05:
            cl.profile_id, cl.score = None, 0.0
        if (cl.profile_id, round(cl.score, 2)) != old:
            if cl.profile_id:
                self.history.append({"stream": sid, "label": cl.label, "name": self.store.get(cl.profile_id).name,
                                     "score": round(cl.score, 3), "clean_s": round(cl.clean_s, 2), "n_emb": cl.n_emb})
                del self.history[:-200]
                log.info("[%s] %s recognised as %s (similarity %.2f after %.1f s clean speech)", sid,
                         cl.label, self.store.get(cl.profile_id).name, cl.score, cl.clean_s)
            self._publish(sid)

    def _name(self, sid: str, label: str, name: str) -> dict:
        if label_index(label) is None:
            raise ValueError(f"not a speaker label: {label!r}")
        st = self._stream(sid)
        cl = st.clusters.setdefault(label, Cluster(label))
        name = name.strip()
        if not name:                                   # un-name: back to automatic
            cl.profile_id, cl.score, cl.manual = None, 0.0, False
            self._publish(sid)
            return {"label": label, "name": None}
        p = self.store.by_name(name)
        if p is None:
            p = self.store.create(name, cl.centroid)
        elif cl.centroid is not None and (p.centroid is None
                                          or float(np.dot(p.centroid, cl.centroid)) >= self.cfg.threshold - 0.1):
            # same name on another label: learn from it only if it sounds like the saved voice
            # (a diarizer label mixing several people would otherwise blur the voice for good)
            self.store.update(p.profile_id, cl.centroid)
        for other in st.clusters.values():             # one person per stream
            if other is not cl and other.profile_id == p.profile_id:
                other.profile_id, other.score, other.manual = None, 0.0, False
        cl.profile_id, cl.score, cl.manual = p.profile_id, 1.0, True
        cl.strict, cl.held = False, None                 # the user says who it is
        self._publish(sid, valid_from=st.cut if st.versioned else None)   # lines since the last cut
        return {"label": label, "name": p.name, "profile_id": p.profile_id,
                "voice_known": p.centroid is not None}

    def _publish(self, sid: str, valid_from: float | None = None) -> None:
        """Send the names. Once the stream has skipped ahead they apply only from `valid_from`
        (default: the newest speech seen), so earlier lines keep the names they were shown with."""
        st = self.streams.get(sid)
        names = {}
        for cl in (st.clusters.values() if st else []):
            p = self.store.get(cl.profile_id) if cl.profile_id else None
            if p is not None:
                names[cl.label] = SpeakerName(name=p.name, profile_id=p.profile_id, score=round(cl.score, 3),
                                              source="user" if cl.manual else "auto")
        vf = None
        if st is not None and st.versioned:
            vf = round(st.now if valid_from is None else valid_from, 3)
        ev = SpeakerNames(stream_id=sid, names=names, valid_from=vf)
        self.last[sid] = ev
        self.emit(ev)
