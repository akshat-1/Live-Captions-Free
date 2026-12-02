"""Gate 4a: name speakers in one meeting, restart, check they are recognised in another.

1. enroll: replay meeting A; afterwards name every diarizer label after the reference speaker
   who said most of its words (what a user clicking the pills would do).
2. test: a fresh engine (restart) replays meeting B with the same people: when is each speaker
   recognised, after how much clean speech, and is the name right?
3. strangers: replay a meeting with different people: nobody may be named.
"""
from __future__ import annotations

import collections
import tempfile
from pathlib import Path

from lcf.bench import metrics as M


def _majority(events, rttm: str) -> dict[str, str]:
    """diarizer label -> reference speaker with most of its single-speaker words."""
    turns = M.read_rttm(rttm)
    t0 = M.audio_t0(events)
    votes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for w in M.final_words(events):
        refs = M.ref_speakers_at(turns, w.t0 - t0, w.t1 - t0)
        if len(refs) == 1:
            votes[w.speaker][refs[0]] += 1
    from lcf.speakers.identify import label_index
    return {lab: c.most_common(1)[0][0] for lab, c in votes.items() if label_index(lab) is not None and c}


def _streams(eng) -> dict:
    """The replay's speaker state, whether or not the engine already closed the stream."""
    return eng.speakers.streams or eng.speakers.closed


def _run(settings, wav: str, duration: float | None, out: Path, tag: str):
    from lcf.engine import Engine
    from lcf.sinks.jsonl import JsonlSink
    from lcf.sources.replay import FileReplaySource
    log = out / f"speakers-{tag}.jsonl"
    eng = Engine(settings, [FileReplaySource(wav, speed=0, duration_s=duration)], [JsonlSink(str(log))])
    if eng.speakers is None:
        raise SystemExit("speaker naming is off: run `lcf-models fetch` (voice model) first")
    eng.run()
    return eng, M.load_events(log)


def run(settings, enroll: tuple[str, str], test: list[tuple[str, str]], strangers: list[tuple[str, str]],
        out: Path, duration: float | None = None, enroll_duration: float | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    s = settings.model_copy(deep=True)
    s.server.sessions_db = str(Path(tempfile.mkdtemp(prefix="lcf-voices-")) / "voices.db")   # fresh voices

    eng, ev = _run(s, enroll[0], enroll_duration, out, "enroll")
    sid = next(iter(_streams(eng)))
    eng.speakers.streams.update(eng.speakers.closed)     # naming needs the meeting's voices
    named = {}
    for label, ref in _majority(ev, enroll[1]).items():
        r = eng.speakers._name(sid, label, ref)          # engine stopped: call the worker method directly
        named[label] = {"name": ref, "voice_known": r["voice_known"]}
    report = {"enrolled": named, "tests": [], "strangers": []}

    for wav, rttm in test:
        eng, ev = _run(s, wav, duration, out, Path(wav).stem)
        truth = _majority(ev, rttm)
        first: dict[str, dict] = {}
        for h in eng.speakers.history:
            first.setdefault(h["label"], h)
        rows = []
        for label, ref in sorted(truth.items()):
            h = first.get(label)
            rows.append({"label": label, "truth": ref, "named": h["name"] if h else None,
                         "correct": bool(h and h["name"] == ref), "clean_s": h["clean_s"] if h else None,
                         "score": h["score"] if h else None,
                         "closest": None if h else getattr(next(iter(_streams(eng).values())).clusters.get(label),
                                                           "best", None),
                         "wrong_later": [x["name"] for x in eng.speakers.history
                                         if x["label"] == label and x["name"] and x["name"] != ref],
                         "dropped": sum(1 for x in eng.speakers.history if x["label"] == label and not x["name"])})
        report["tests"].append({"meeting": Path(wav).stem, "speakers": rows})

    for wav, rttm in strangers:
        eng, ev = _run(s, wav, duration, out, Path(wav).stem)
        report["strangers"].append({"meeting": Path(wav).stem,
                                    "named": [(h["label"], h["name"], h["score"]) for h in eng.speakers.history if h["name"]]})
    return report


def gate_rows(rep: dict) -> list[tuple[str, str, bool | None]]:
    rows: list[tuple[str, str, bool | None]] = []
    rows.append(("speakers named in the first meeting", ", ".join(f"{k}={v['name']}" for k, v in sorted(rep["enrolled"].items())),
                 all(v["voice_known"] for v in rep["enrolled"].values()) and bool(rep["enrolled"])))
    for t in rep["tests"]:
        sp = t["speakers"]
        # per real person: recognised if any diarizer label of theirs got their name (the diarizer
        # sometimes splits one person over two labels; only one of them may carry the name)
        people: dict[str, dict | None] = {}
        for r in sp:
            best = people.get(r["truth"])
            if r["correct"] and (best is None or r["clean_s"] < best["clean_s"]):
                people[r["truth"]] = r
            else:
                people.setdefault(r["truth"], None)
        ok = {p: r for p, r in people.items() if r}
        fast = [r for r in ok.values() if r["clean_s"] <= 3.5]
        wrong = [r for r in sp if (r["named"] and not r["correct"]) or r["wrong_later"]]
        detail = "; ".join(f"{p}: " + (f"after {r['clean_s']:.1f} s ({r['score']:.2f})" if r else "not recognised")
                           for p, r in sorted(people.items()))
        rows.append((f"{t['meeting']}: returning people recognised", f"{len(ok)}/{len(people)} — {detail}",
                     len(ok) == len(people)))
        rows.append((f"{t['meeting']}: recognised within 3 s of clean speech", f"{len(fast)}/{len(people)}", None))
        rows.append((f"{t['meeting']}: wrong names", f"{len(wrong)}", not wrong))
    for st in rep["strangers"]:
        rows.append((f"{st['meeting']} (other people): nobody named",
                     ", ".join(f"{a}->{b} ({c:.2f})" for a, b, c in st["named"]) or "none named", not st["named"]))
    return rows
