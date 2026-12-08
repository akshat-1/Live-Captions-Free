"""Measure a captioning session (from its event log) against a reference speaker timing (RTTM).

Time bases: event times are session seconds. A replayed file's sample 0 sits at session time
`audio_t0` (reported in Status events), and if replay started at `--start S` the file time of a
stream position x is S + x. So: session = audio_t0 + (file_time - start_offset).
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from lcf.events import Activity, Commit, Relabel, Status, Tentative, from_json


def load_events(path: str | Path) -> list:
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(from_json(line))
    return out


@dataclass
class RefTurn:
    t0: float
    t1: float
    speaker: str


def read_rttm(path: str | Path) -> list[RefTurn]:
    turns = []
    for line in Path(path).read_text().splitlines():
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            t0, d = float(f[3]), float(f[4])
            turns.append(RefTurn(t0, t0 + d, f[7]))
    return sorted(turns, key=lambda t: t.t0)


def audio_t0(events: list) -> float:
    for e in events:
        if isinstance(e, Status) and "audio_t0" in e.detail and e.detail.get("audio_s", 0) > 0:
            return float(e.detail["audio_t0"])
    return 0.0


@dataclass
class FinalWord:
    w: str
    t0: float
    t1: float
    speaker: str
    seg_id: str
    first_commit_emit: float
    guessed: bool = False
    unknown: bool = False


UNKNOWN = "SPEAKER_??"


def final_words(events: list) -> list[FinalWord]:
    """Last version of every caption line, with relabels applied, flattened to words."""
    last: dict[str, Commit] = {}
    first_emit: dict[tuple[str, int], float] = {}
    for e in events:
        if isinstance(e, Commit):
            last[e.seg_id] = e
            for i, _ in enumerate(e.words):
                first_emit.setdefault((e.seg_id, i), e.t_emit)
        elif isinstance(e, Relabel):
            for sid in e.seg_ids:
                if sid in last:
                    last[sid] = last[sid].model_copy(update={"speaker": e.new_speaker})
    out = []
    for sid, c in last.items():
        for i, w in enumerate(c.words):
            unk = bool(w.unknown or w.unsure)
            out.append(FinalWord(w.w, w.t0, w.t1, UNKNOWN if unk else c.speaker, sid, first_emit[(sid, i)],
                                 bool(w.guessed), unk))
    return sorted(out, key=lambda w: w.t0)


def ref_speakers_at(turns: list[RefTurn], t0: float, t1: float) -> list[str]:
    """Reference speakers overlapping [t0, t1] by at least half of the word (or all of a short turn)."""
    dur = max(t1 - t0, 1e-3)
    res = []
    for t in turns:
        ov = min(t1, t.t1) - max(t0, t.t0)
        if ov > 0 and (ov >= 0.5 * dur or ov >= 0.5 * (t.t1 - t.t0)):
            res.append(t.speaker)
    return sorted(set(res))


def attribution_blocks(words: list[FinalWord], turns: list[RefTurn], to_file_time, block: int = 4) -> dict:
    """Attribution when the diarizer restarts with fresh labels (G2b amendment 6): labels come in
    blocks of `block` (SPEAKER_01-04, 05-08, ...), one block per restart. Each block gets its own
    best one-to-one mapping to the reference speakers; with one block this equals attribution()."""
    def blk(label: str) -> int:
        return (int(label[8:]) - 1) // block if label.startswith("SPEAKER_") and label[8:].isdigit() else -1
    groups: dict[int, list] = {}
    for w in words:
        groups.setdefault(blk(w.speaker), []).append(w)
    unknown = groups.pop(-1, [])
    best = n = nk = n_unknown = 0
    for ws in groups.values():
        a = attribution(ws, turns, to_file_time)
        n += a["words_scored"]
        nk += a["words_scored"] - a["words_unknown"]
        best += round(a["accuracy_labelled"] * (a["words_scored"] - a["words_unknown"])) \
            if a["words_scored"] - a["words_unknown"] else 0
    if unknown:
        a = attribution(unknown, turns, to_file_time)
        n += a["words_scored"]
        n_unknown = a["words_unknown"]
    return {"accuracy": best / n if n else float("nan"), "words_scored": n,
            "accuracy_labelled": best / nk if nk else float("nan"), "words_unknown": n_unknown,
            "blocks": len(groups)}


def attribution(words: list[FinalWord], turns: list[RefTurn], to_file_time) -> dict:
    """Word-level speaker attribution accuracy with the best one-to-one hyp->ref speaker mapping."""
    single: list[tuple[str, str]] = []
    n_overlap = n_nospk = 0
    for w in words:
        refs = ref_speakers_at(turns, to_file_time(w.t0), to_file_time(w.t1))
        if not refs:
            n_nospk += 1
        elif len(refs) > 1:
            n_overlap += 1
        else:
            single.append((w.speaker, refs[0]))
    n_unknown = sum(1 for h, _ in single if h == UNKNOWN)
    single_known = [(h, r) for h, r in single if h != UNKNOWN]   # SPEAKER_?? is never mapped
    hyp = sorted({h for h, _ in single_known})
    ref = sorted({r for _, r in single})
    counts = {(h, r): 0 for h in hyp for r in ref}
    for h, r in single_known:
        counts[(h, r)] += 1
    best, best_map = 0, {}
    # brute force is fine: <= ~6 labels on each side
    if len(hyp) <= len(ref):
        for perm in itertools.permutations(ref, len(hyp)):
            m = dict(zip(hyp, perm))
            sc = sum(counts[(h, m[h])] for h in hyp)
            if sc > best:
                best, best_map = sc, m
    else:
        for perm in itertools.permutations(hyp, len(ref)):
            m = dict(zip(perm, ref))
            sc = sum(counts[(h, r)] for h, r in m.items())
            if sc > best:
                best, best_map = sc, m
    n = len(single)
    nk = n - n_unknown
    return {"accuracy": best / n if n else float("nan"), "words_scored": n,
            "accuracy_labelled": best / nk if nk else float("nan"), "words_unknown": n_unknown,
            "words_in_overlap": n_overlap, "words_outside_ref_speech": n_nospk,
            "mapping": best_map, "hyp_speakers": hyp, "ref_speakers": ref}


def ttft(events: list, turns: list[RefTurn], to_session, min_gap: float = 1.0) -> dict:
    """Time from a reference speech onset (after >= min_gap of no speech) to the first tentative
    text for that speech."""
    tents = [e for e in events if isinstance(e, Tentative) and e.text and e.words]
    onsets, last_end = [], -1e9
    for t in turns:
        if t.t0 - last_end >= min_gap:
            onsets.append(t.t0)
        last_end = max(last_end, t.t1)
    vals, missed = [], 0
    for on in onsets:
        s_on = to_session(on)
        hit = next((e for e in tents if e.t_emit >= s_on - 0.05 and e.words[0].t0 >= s_on - 0.6
                    and e.words[0].t0 <= s_on + 2.0), None)
        if hit is None:
            missed += 1
            continue
        vals.append(hit.t_emit - s_on)
    return _summary(vals) | {"onsets": len(onsets), "onsets_without_text": missed}


def _onsets(turns: list[RefTurn], min_gap: float) -> list[float]:
    onsets, last_end = [], -1e9
    for t in turns:
        if t.t0 - last_end >= min_gap:
            onsets.append(t.t0)
        last_end = max(last_end, t.t1)
    return onsets


def feedback_latency(events: list, turns: list[RefTurn], to_session, min_gap: float = 1.0) -> dict:
    """Time from a reference speech onset to the first *visual feedback*: a "speaking…" marker
    (Activity start) or tentative text, whichever comes first. If a marker is already showing at
    the onset (the voice gate was still open from earlier speech) the feedback time is 0."""
    acts = [e for e in events if isinstance(e, Activity)]
    tents = [e for e in events if isinstance(e, Tentative) and e.text and e.words]
    vals, missed, already = [], 0, 0
    for on in _onsets(turns, min_gap):
        s_on = to_session(on)
        showing = False
        for e in acts:                      # marker state at the onset instant
            if e.t_emit > s_on:
                break
            showing = e.state == "start"
        if showing:
            already += 1
            vals.append(0.0)
            continue
        cands = [e.t_emit for e in acts if e.state == "start" and e.t_emit >= s_on - 0.05
                 and s_on - 0.6 <= e.t_speech <= s_on + 2.0]
        cands += [e.t_emit for e in tents if e.t_emit >= s_on - 0.05
                  and s_on - 0.6 <= e.words[0].t0 <= s_on + 2.0]
        if not cands:
            missed += 1
            continue
        vals.append(min(cands) - s_on)
    return _summary(vals) | {"onsets": len(_onsets(turns, min_gap)), "onsets_without_feedback": missed,
                             "marker_already_showing": already}


def commit_latency(words: list[FinalWord]) -> dict:
    after_end = [w.first_commit_emit - w.t1 for w in words]
    after_start = [w.first_commit_emit - w.t0 for w in words]
    return {"from_word_end": _summary(after_end), "from_word_start": _summary(after_start)}


def status_summary(events: list) -> dict:
    st = [e for e in events if isinstance(e, Status)]
    lag = [e.lag_ms for e in st if e.state == "attached"]
    return {"lag_ms": _summary(lag), "peak_vram_mb": max([e.vram_mb for e in st] or [0]),
            "peak_rss_mb": max([e.rss_mb for e in st] or [0]),
            "dropped_blocks": max([e.dropped_blocks for e in st] or [0])}


def _summary(v: list[float]) -> dict:
    if not v:
        return {"n": 0}
    a = np.asarray(v, dtype=float)
    return {"n": int(a.size), "p50": round(float(np.percentile(a, 50)), 3),
            "p95": round(float(np.percentile(a, 95)), 3), "max": round(float(a.max()), 3),
            "mean": round(float(a.mean()), 3)}


def dump(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, default=str))
