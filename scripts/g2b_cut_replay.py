"""G2b round 2, amendment 5: the cut-replay experiment.

ES2004a replayed at full speed on the CPU diarizer (gpu-lite) with skip-aheads forced at fixed audio
positions: a battery run's own cut times, or a synthetic pattern for a diarizer at 0.78x real time.
The identifier is told the diarizer has recovered 60 s of audio after the last cut (the replay has
no wall clock). Scored like the battery gate (labelled accuracy, unknown %, names word by word).

  python scripts/g2b_cut_replay.py --pattern batt-plugin --candidate as-is
  python scripts/g2b_cut_replay.py --table          # reports/g2b/cut-replay.json / .md

Patterns: batt-turbo-off, batt-turbo-on, batt-plugin, syn10, syn20 (max_backlog_s 10 / 20, 1 s kept),
syn10k5 (max_backlog_s 10, 5 s kept: cuts come more often).
Candidates (amendment 5): as-is (1 s kept, no reset), keep5 (5 s kept), reset (diarizer cleared at
recovery). Amendment 6: opt2 (diarizer restarted with fresh labels at every cut and at recovery, 5 s
kept). Amendment 8: keep5 (5 s kept, no restart at cuts, one restart at recovery) is the engine
default; the conditions below are fixed in docs/manual/G2b-gate.md before the run.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gate_g2b_r2 as G  # noqa: E402

from lcf.bench import gates  # noqa: E402
from lcf.bench import metrics as M  # noqa: E402

SR = 16000
OUT = G.OUT
WAV, RTTM = G.CLIPS2["es2004a"]
RECOVER_AFTER_S = 60.0
SPEED = 0.78                    # batt-turbo-off: 480 / 617 ms per step


def run_cuts(run: str) -> tuple[list[tuple[float, float]], float]:
    """A battery run's skip-aheads in file seconds, and the audio length."""
    r = json.loads((OUT / f"{run}.json").read_text())
    ev = M.load_events(str(OUT / f"{run}-clip.jsonl"))
    a0 = M.audio_t0(ev)
    g = r["info"]["g2b"]
    return sorted((a - a0, b - a0) for a, b in g["jumps"]), g["audio_s"]


def synthetic(max_backlog: float, total: float, keep: float = 1.0) -> list[tuple[float, float]]:
    """A diarizer at SPEED x real time: when it is max_backlog behind, it skips to now - keep."""
    cuts, front, t, dt = [], 0.0, 0.0, 0.1
    while t < total:
        t += dt
        front += SPEED * dt
        if t - front > max_backlog:
            b = round((t - keep) // 0.08 * 0.08, 3)
            cuts.append((round(front, 3), b))
            front = b
    return cuts


def pattern(name: str) -> list[tuple[float, float]]:
    total = 1049.0
    if name == "syn10":
        return synthetic(10.0, total)
    if name == "syn20":
        return synthetic(20.0, total)
    if name == "syn10k5":
        return synthetic(10.0, total, keep=5.0)
    return run_cuts(name)[0]


def apply(cuts, candidate: str) -> list[tuple[float, float]]:
    if candidate in ("keep5", "opt2"):
        return [(a, b - 4.0) for a, b in cuts if b - 4.0 > a + 0.08]
    return list(cuts)


def label_accuracy(words, after: float | None = None) -> float | None:
    turns = M.read_rttm(str(RTTM))
    lab = [w for w in words if not w[5] and w[3] != M.UNKNOWN]
    refs = {}
    for w in lab:
        rs = M.ref_speakers_at(turns, w[1], w[2])
        if len(rs) == 1:
            refs[(w[1], w[2])] = rs[0]
    cnt: dict = collections.defaultdict(collections.Counter)
    for w in lab:
        r = refs.get((w[1], w[2]))
        if r:
            cnt[w[3]][r] += 1
    m = {k: c.most_common(1)[0][0] for k, c in cnt.items()}
    sel = [w for w in lab if (w[1], w[2]) in refs and (after is None or w[1] >= after)]
    return round(100 * sum(m[w[3]] == refs[(w[1], w[2])] for w in sel) / len(sel), 2) if sel else None


def names_in_limited(ev, cuts, recover_at) -> list[dict]:
    """Amendment 8, condition 5: SpeakerNames events carrying a name, emitted while the audio position
    is in [first cut start, recovery or end of file). The audio position at emission is the end of
    the latest committed word before the event, in file seconds (t_emit is the wall clock in a
    max-speed replay)."""
    from lcf.events import Commit, SpeakerNames
    if not cuts:
        return []
    t0 = M.audio_t0(ev)
    end = recover_at if recover_at is not None else float("inf")
    pos, out = 0.0, []
    for e in ev:
        if isinstance(e, Commit) and e.words:
            pos = max(pos, max(w.t1 for w in e.words) - t0)
        elif isinstance(e, SpeakerNames) and e.names and cuts[0][0] <= pos < end:
            out.append({"audio_s": round(pos, 1), "names": {k: v.name for k, v in e.names.items()}})
    return out


# Amendment 8, fixed before the keep5 run: bars from the as-is rows at 4affee1.
A8_ACC = {"batt-plugin": 97.42, "batt-turbo-off": 98.18, "batt-turbo-on": 98.31, "syn10k5": 98.21}
A8_UNKNOWN = {"batt-plugin": 7.681, "batt-turbo-off": 20.831, "batt-turbo-on": 23.03}


def a8_verdict(r: dict) -> str:
    if r.get("candidate") != "keep5" or r.get("pattern") not in A8_ACC:
        return ""
    why = []
    acc = r.get("accuracy_labelled_blocks") or 0
    if acc < 97.0:
        why.append("acc<97")
    if acc < A8_ACC[r["pattern"]]:
        why.append(f"acc<{A8_ACC[r['pattern']]}")
    if r["pattern"] in A8_UNKNOWN and r["unknown_pct"] > A8_UNKNOWN[r["pattern"]]:
        why.append(f"unknown>{A8_UNKNOWN[r['pattern']]}")
    if r["wrong_names"] or r["strangers_named"] or r["guessed_pct"]:
        why.append("wrong/stranger/guessed")
    if r.get("names_in_limited_mode") is None or r["names_in_limited_mode"]:
        why.append("name in limited mode")
    return "PASS" if not why else "FAIL: " + ", ".join(why)


def run(pat: str, cand: str) -> dict:
    from lcf.engine import Engine
    cuts = pattern(pat) if pat.startswith("syn") else apply(pattern(pat), cand)
    last = cuts[-1][1] if cuts else 0.0
    rec = last + RECOVER_AFTER_S
    total = 1049.0
    Engine.forced_cuts = {"cuts": [(int(a * SR), int(b * SR)) for a, b in cuts],
                          "recover_at": int(rec * SR) if rec < total else None}
    defaults = Engine.RESET_ON_JUMP, Engine.RESET_ON_RECOVERY
    Engine.RESET_ON_JUMP = cand == "opt2"
    Engine.RESET_ON_RECOVERY = cand in ("opt2", "reset", "keep5")
    s = G.settings_r2("default", [])
    name = f"cutreplay-{pat}-{cand}"
    log = OUT / f"{name}-clip.jsonl"
    ev, info = gates.run_engine_on_file(s, str(WAV), str(log), 0.0, None, None)
    Engine.forced_cuts = None
    Engine.RESET_ON_JUMP, Engine.RESET_ON_RECOVERY = defaults
    sc = G.score(ev, str(RTTM), info, "es2004a")
    g = info.get("g2b", {})
    nm = sc["names"]
    rep = {"pattern": pat, "candidate": cand, "cuts": len(cuts), "skipped_s": round(sum(b - a for a, b in cuts), 1),
           "recover_at_file_s": round(rec, 1) if rec < total else None,
           "accuracy_labelled": round((sc["score"]["attribution"].get("accuracy_labelled") or 0) * 100, 2),
           "accuracy_labelled_own_map": label_accuracy(sc["words"]),
           "accuracy_labelled_blocks": round((sc["score"].get("attribution_blocks", {}).get("accuracy_labelled")
                                              or 0) * 100, 2),
           "accuracy_after_last_cut": label_accuracy(sc["words"], after=last),
           "unknown_pct": sc["unknown_pct"], "guessed_pct": sc["guessed_pct"],
           "wrong_names": nm["wrong_names"], "strangers_named": nm["strangers_named"], "unverified": nm["unverified"],
           "names": [{k: x[k] for k in ("label", "name", "at_s", "words_under", "wrong")} for x in nm["shown"]],
           "first_cut_file_s": cuts[0][0] if cuts else None,
           "names_in_limited_mode": len(lim := names_in_limited(ev, cuts, rec if rec < total else None)),
           "names_in_limited_mode_events": lim,
           "labels_shown": len({w[3] for w in sc["words"] if not w[5] and w[3] != M.UNKNOWN}),
           "diar_jumps_engine": len(g.get("jumps", [])), "errors": info.get("errors"),
           "diar_step_ms_p50": info.get("diar_step_ms_p50")}
    (OUT / f"{name}.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "names"}), flush=True)
    return rep


def table() -> None:
    rows = [json.loads(f.read_text()) for f in sorted(OUT.glob("cutreplay-*.json"))]
    for r in rows:
        clip = OUT / f"cutreplay-{r['pattern']}-{r['candidate']}-clip.jsonl"
        if "names_in_limited_mode" not in r and clip.exists():
            cuts = pattern(r["pattern"]) if r["pattern"].startswith("syn") else apply(pattern(r["pattern"]),
                                                                                      r["candidate"])
            lim = names_in_limited(M.load_events(str(clip)), cuts, r.get("recover_at_file_s"))
            r["names_in_limited_mode"], r["names_in_limited_mode_events"] = len(lim), lim
        r["a8"] = a8_verdict(r)
    (OUT / "cut-replay.json").write_text(json.dumps(rows, indent=1))
    cols = ["pattern", "candidate", "cuts", "skipped_s", "accuracy_labelled", "accuracy_labelled_blocks",
            "accuracy_labelled_own_map", "accuracy_after_last_cut",
            "unknown_pct", "guessed_pct", "wrong_names", "strangers_named", "unverified", "names_in_limited_mode",
            "labels_shown", "a8", "note"]
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        L.append("| " + " | ".join(str(r.get(c)) for c in cols) + " |")
    (OUT / "cut-replay.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", choices=["batt-turbo-off", "batt-turbo-on", "batt-plugin", "syn10", "syn20",
                                                "syn10k5"])
    ap.add_argument("--candidate", choices=["as-is", "keep5", "reset", "opt2"], default="as-is")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.table:
        table()
    else:
        run(a.pattern, a.candidate)


if __name__ == "__main__":
    main()
