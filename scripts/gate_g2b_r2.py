"""Milestone G2b, round 2: runs and verdicts under docs/manual/G2b-gate.md (round 2).

  python scripts/gate_g2b_r2.py --enrol                       # voice store from ES2004b, FEE013 left out
  python scripts/gate_g2b_r2.py --run batt-turbo-off --gate battery --min-start-pct 90 --turbo off
  python scripts/gate_g2b_r2.py --run batt-plugin --gate battery --min-start-pct 45 --plugin-at 600
  python scripts/gate_g2b_r2.py --run pin-spin-r2-1 --variant default            # AC gate
  python scripts/gate_g2b_r2.py --run pin-spin-60min --variant default --clip long60
  python scripts/gate_g2b_r2.py --run pauses-r2 --variant default --clip pauses
  python scripts/gate_g2b_r2.py --rescore                      # recompute every round-2 verdict
  python scripts/gate_g2b_r2.py --summary

Variants: default = what ships (safeguard on; pinning + spinning follow the power source);
baseline = not pinned, spinning on (round-1 definition); pin-nospin = pinned, spinning off.
Every run uses a temporary copy of the enrolled voice store (never the user's own).
"""
from __future__ import annotations

import argparse
import collections
import json
import shutil
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gate_g2b import (CLIPS, OUT, SILENCE, HwSampler, battery, gpu_apps, merge, on_ac,  # noqa: E402
                      parse_set, pause_metrics, power_profile, watch_battery)
from lcf.bench import gates, metrics as M  # noqa: E402
from lcf.config import load_settings  # noqa: E402

AMI = Path.home() / ".cache/lcf/ami"
WORDS = AMI / "annotations/words"
VOICES = OUT / "voices-r2.db"
STRANGER = "FEE013"
R2_VARIANTS = {
    "default": {},
    "baseline": {"diar": {"pin_cores": "off", "allow_spinning": "on"}},
    "pin-nospin": {"diar": {"pin_cores": "on", "allow_spinning": "off"}},
}
CLIPS2 = {**CLIPS, "long60": (AMI / "long60.wav", AMI / "long60.rttm")}
RAPL = Path("/sys/class/powercap/intel-rapl:0")
NO_TURBO = Path("/sys/devices/system/cpu/intel_pstate/no_turbo")


def settings_r2(variant: str, extra: list[str], voices: Path | None = VOICES):
    over = merge(merge(R2_VARIANTS[variant], parse_set(extra)), {"runtime": {"profile": "gpu-lite"}})
    s = load_settings(**over)
    tmp = Path(tempfile.mkdtemp(prefix="lcf-g2b-voices-")) / "voices.db"
    if voices is not None and voices.exists():
        shutil.copy(voices, tmp)
    s.server.sessions_db = str(tmp)                    # never the user's own store
    return s


# ---- power / energy sampling ----------------------------------------------------------------
def rapl_uj() -> int | None:
    try:
        return int((RAPL / "energy_uj").read_text())
    except (OSError, ValueError):
        return None


def turbo_on() -> bool | None:
    try:
        return NO_TURBO.read_text().strip() == "0"
    except OSError:
        return None


class PowerSampler(threading.Thread):
    """Once a second: (s since start, on mains, battery Wh, package energy J since start)."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.series: list = []
        self._stop = threading.Event()
        try:
            self.wrap = int((RAPL / "max_energy_range_uj").read_text())
        except (OSError, ValueError):
            self.wrap = None

    def run(self) -> None:
        t0, e0 = time.monotonic(), rapl_uj()
        prev, acc = e0, 0
        while not self._stop.wait(1.0):
            e = rapl_uj()
            if e is not None and prev is not None:
                d = e - prev
                if d < 0 and self.wrap:
                    d += self.wrap
                acc += d
            prev = e
            b = battery()
            self.series.append([round(time.monotonic() - t0, 1), on_ac(), b.get("energy_wh"),
                                None if e0 is None else round(acc / 1e6, 1)])

    def stop(self) -> dict:
        self._stop.set()
        s = self.series
        out = {"series_cols": ["s", "ac", "battery_wh", "package_j"], "series": s}
        if s and s[-1][3] is not None and s[-1][0] > 0:
            out["package_j"] = s[-1][3]
            out["package_w_mean"] = round(s[-1][3] / s[-1][0], 2)
        else:
            out["package_j"] = None
        return out


# ---- reference transcript, names --------------------------------------------------------------
def ami_words(meeting: str) -> list[tuple[float, str]]:
    out = []
    for f in sorted(WORDS.glob(f"{meeting}.*.words.xml")):
        for el in ET.parse(f).getroot():
            if el.tag == "w" and el.get("punc") != "true" and el.text and el.get("starttime"):
                out.append((float(el.get("starttime")), el.text))
    return sorted(out)


def ref_segments(clip: str) -> list[tuple[str, float, float]] | None:
    if clip == "es2004a":
        return [("ES2004a", 0.0, 1e9)]
    if clip == "long60":
        meta = json.loads((AMI / "long60.json").read_text())
        return [(x["meeting"], x["offset_s"], x["duration_s"]) for x in meta["segments"]]
    return None


def caption_wer(clip: str, words, to_file, audio_s: float | None = None) -> dict | None:
    """Committed words vs the AMI manual transcript (G2b-gate.md round 2: simple normalisation)."""
    from lcf.bench.wer import edits, simple_norm
    segs = ref_segments(clip)
    if segs is None or not WORDS.exists():
        return None
    errs = n = 0
    for meeting, off, dur in segs:           # one sequence per meeting (long60: two)
        if audio_s is not None:              # a shortened run (--duration): only the audio it heard
            dur = min(dur, audio_s - off)
        if dur <= 0:
            continue
        ref = [w for t, w in ami_words(meeting) if t < dur]
        hyp = [w.w for w in words if off <= to_file(w.t0) < off + dur]
        r, h = simple_norm(" ".join(ref)).split(), simple_norm(" ".join(hyp)).split()
        errs += edits(r, h)
        n += len(r)
    return {"wer": round(100 * errs / max(n, 1), 2), "errors": errs, "ref_words": n, "normalizer": "simple"}


def names_check(events, rttm: str, to_file, jumps: list) -> dict:
    """Every name shown, judged word by word (amendment 5): the words shown under a name are its
    label's words from when the name appears until it is withdrawn or replaced (lines resolve names
    by start time, lcf.names). Wrong: another person has >= 3 single-speaker words under it, or the
    named person is not their majority. Stranger: FEE013 has >= 3 words under a name. No
    single-speaker word under a name: "unverified" (listed, not wrong)."""
    from lcf.events import Commit, Relabel, SpeakerNames
    from lcf.names import NameHistory
    turns = M.read_rttm(rttm)
    hist = NameHistory()
    segs: dict = {}                      # seg_id -> (stream, label, line t0, [(t0, t1)])
    shown_as: dict = {}                  # (seg_id, word index) -> name it is currently shown with
    inst: list = []                      # name instances: {label, name, at, votes}
    active: dict = {}                    # (stream, label) -> instance index
    ref_cache: dict = {}

    def ref(t0, t1):
        k = (t0, t1)
        if k not in ref_cache:
            rs = M.ref_speakers_at(turns, to_file(t0), to_file(t1))
            ref_cache[k] = rs[0] if len(rs) == 1 else None
        return ref_cache[k]

    def resolve(seg_ids):
        for sid in seg_ids:
            stream, lab, lt0, ws = segs[sid]
            n = hist.name(stream, lab, lt0) if lab != M.UNKNOWN else None
            for i, (t0, t1, unk) in enumerate(ws):
                if unk or n is None:
                    shown_as.pop((sid, i), None)
                    continue
                if shown_as.get((sid, i)) == n:
                    continue
                shown_as[(sid, i)] = n
                j = active.get((stream, lab))
                if j is None or inst[j]["name"] != n:       # an earlier line keeps an old name
                    j = max((k for k, x in enumerate(inst) if x["key"] == (stream, lab) and x["name"] == n),
                            default=None)
                if j is None:
                    continue
                inst[j]["words"][(round(t0, 3), round(t1, 3))] = ref(t0, t1) or "multi/none"

    for e in events:
        if isinstance(e, Commit):
            segs[e.seg_id] = (e.stream_id, e.speaker, e.t0, [(w.t0, w.t1, bool(w.unknown)) for w in e.words])
            for k in [k for k in shown_as if k[0] == e.seg_id]:
                shown_as.pop(k)
            resolve([e.seg_id])
        elif isinstance(e, Relabel):
            for sid in e.seg_ids:
                if sid in segs:
                    st_, _, lt0, ws = segs[sid]
                    segs[sid] = (st_, e.new_speaker, lt0, ws)
            resolve([sid for sid in e.seg_ids if sid in segs])
        elif isinstance(e, SpeakerNames):
            hist.apply(e.stream_id, {k: v.name for k, v in e.names.items()}, e.valid_from)
            latest = hist.latest(e.stream_id)
            for (stream, lab), j in list(active.items()):
                if stream == e.stream_id and latest.get(lab) != inst[j]["name"]:
                    active.pop((stream, lab))
            for lab, sn in e.names.items():
                if (e.stream_id, lab) not in active:
                    inst.append({"key": (e.stream_id, lab), "label": lab, "name": sn.name, "source": sn.source,
                                 "at_s": round(to_file(e.t_emit), 1), "words": {}})
                    active[(e.stream_id, lab)] = len(inst) - 1
            resolve([sid for sid, v in segs.items() if v[0] == e.stream_id])
    shown = []
    for x in inst:
        votes = collections.Counter(x["words"].values())        # each word once
        v = {k: n for k, n in votes.items() if k != "multi/none"}
        others = {k: n for k, n in v.items() if k != x["name"]}
        verified = bool(v)
        wrong = verified and (any(n >= 3 for n in others.values()) or max(v, key=v.get) != x["name"])
        shown.append({"label": x["label"], "name": x["name"], "source": x["source"], "at_s": x["at_s"],
                      "words_under": dict(votes), "verified": verified, "wrong": wrong,
                      "stranger": v.get(STRANGER, 0) >= 3})
    return {"rule": "word by word (amendment 5)", "shown": shown,
            "wrong_names": sum(1 for x in shown if x["wrong"]),
            "strangers_named": sum(1 for x in shown if x["stranger"]),
            "unverified": sum(1 for x in shown if not x["verified"]),
            "people_named": sorted({x["name"] for x in shown if x["verified"] and not x["wrong"]})}


# ---- enrolment -------------------------------------------------------------------------------
def enrol() -> None:
    from lcf.bench import speakers as SP
    if VOICES.exists():
        VOICES.unlink()
    s = settings_r2("default", [], voices=None)
    s.server.sessions_db = str(VOICES)
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    eng, ev = SP._run(s, str(AMI / "ES2004b.wav"), None, raw, "enrol-r2")     # amendment 3: whole meeting
    sid = next(iter(SP._streams(eng)))
    eng.speakers.streams.update(eng.speakers.closed)
    named, skipped = {}, {}
    for label, ref in SP._majority(ev, str(AMI / "ES2004b.rttm")).items():
        if ref == STRANGER:
            skipped[label] = ref
            continue
        r = eng.speakers._name(sid, label, ref)
        named[label] = {"name": ref, "voice_known": r["voice_known"]}
    eng.speakers.store.close()
    rep = {"from": "ES2004b (whole, 39 min), max speed, gpu-lite default", "named": named,
           "left_out (stranger)": STRANGER, "labels_not_named": skipped}
    (OUT / "voices-r2.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


# ---- one run ---------------------------------------------------------------------------------
def run(a) -> dict:
    from lcf import cpu_topology
    OUT.mkdir(parents=True, exist_ok=True)
    if not VOICES.exists() and a.clip != "pauses":
        raise SystemExit("no voice store: run --enrol first")
    s = settings_r2(a.variant, a.set)
    cond = {"ac": on_ac(), "power_profile": power_profile(), "turbo": turbo_on(), "gpu_apps_before": gpu_apps(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"), "rapl_readable": rapl_uj() is not None}
    if a.gate == "battery":
        b = battery()
        if cond["ac"] is not False:
            raise SystemExit("battery run: unplug the charger first")
        if b.get("capacity_pct", 0) < a.min_start_pct:
            raise SystemExit(f"battery run: charge {b.get('capacity_pct')} % < {a.min_start_pct} % required")
        if a.turbo and cond["turbo"] is not None and cond["turbo"] != (a.turbo == "on"):
            raise SystemExit(f"battery run: turbo is {'on' if cond['turbo'] else 'off'}, this run needs {a.turbo}")
        watch_battery(20)
    elif cond["ac"] is False:
        raise SystemExit("AC run: plug the charger in")
    if cond["gpu_apps_before"] and not a.force:
        raise SystemExit(f"GPU in use by {cond['gpu_apps_before']}; not starting (--force to override)")
    if a.cooldown:
        print(f"cooldown {a.cooldown} s ...", flush=True)
        time.sleep(a.cooldown)
    split = cpu_topology.perf_and_other_cpus()
    hw, pw = HwSampler(split[0] if split else []), PowerSampler()
    hw.start()
    pw.start()
    clip, rttm = CLIPS2[a.clip]
    log = OUT / f"{a.run}-clip.jsonl"
    if a.plugin_at:
        def prompts():
            t0 = time.monotonic()
            for at, msg in ((a.plugin_at - 60, "in 60 s"), (a.plugin_at - 10, "in 10 s"), (a.plugin_at, "NOW")):
                time.sleep(max(0.0, t0 + at - time.monotonic()))
                print(f"=== PLUG THE CHARGER IN {msg} ({time.strftime('%T')})", flush=True)
        threading.Thread(target=prompts, daemon=True).start()
    cond["battery_start"] = battery()
    t_start = time.monotonic()
    ev, info = gates.run_engine_on_file(s, str(clip), str(log), 1.0, None, a.duration or None)
    wall = time.monotonic() - t_start
    info["max_backlog_s"] = s.diar.max_backlog_s
    cond["hw"] = hw.stop()
    cond["power"] = pw.stop()
    cond["battery_end"], cond["ac_end"], cond["turbo_end"] = battery(), on_ac(), turbo_on()
    b0, b1 = cond["battery_start"], cond["battery_end"]
    if b0 and b1 and cond["ac"] is False:
        cond["battery_used_wh"] = round(b0["energy_wh"] - b1["energy_wh"], 2)
    rep: dict = {"run": a.run, "variant": a.variant, "clip": a.clip, "set": a.set, "gate": a.gate,
                 "round": 2, "conditions": cond, "wall_s": round(wall, 1), "info": info,
                 "gate_definition": "docs/manual/G2b-gate.md (round 2)", "plugin_at_s": a.plugin_at or None}
    if a.gate == "ac" and a.clip == "es2004a" and not a.no_silence:
        sev, sinfo = gates.run_engine_on_file(s, str(SILENCE), str(OUT / f"{a.run}-silence.jsonl"), 0.0, None, None)
        rep["silence_words"] = len(M.final_words(sev))
    rep.update(score(ev, str(rttm), info, a.clip))
    rep["checks"] = checks(rep)
    (OUT / f"{a.run}.json").write_text(json.dumps(rep, indent=1, default=str))
    (OUT / f"{a.run}.md").write_text(markdown(rep))
    print(markdown(rep), flush=True)
    return rep


def score(ev, rttm: str, info: dict, clip: str) -> dict:
    sc = gates.score_clip(ev, rttm, None)
    t0 = M.audio_t0(ev)
    to_file = lambda t: t - t0  # noqa: E731
    words = M.final_words(ev)
    g = info.get("g2b", {})
    n = max(len(words), 1)
    out = {"score": sc,
           "words": [[w.w, round(to_file(w.t0), 3), round(to_file(w.t1), 3), w.speaker, w.guessed, w.unknown]
                     for w in words],
           "words_cols": ["w", "t0_file_s", "t1_file_s", "speaker", "guessed", "unknown"],
           "guessed_pct": round(100 * sum(w.guessed for w in words) / n, 3),
           "unknown_pct": round(100 * sum(w.unknown for w in words) / n, 3),
           "names": names_check(ev, rttm, to_file, g.get("jumps", [])),
           "wer": caption_wer(clip, words, to_file, g.get("audio_s"))}
    bl = g.get("backlog_series") or []
    mw = g.get("max_wait_final_ms") or 2500
    if bl:
        from lcf.fusion.pacing import BacklogWatchdog
        out["backlog"] = {"p95_ms": float(np.percentile([b for _, b in bl], 95)), "max_ms": max(b for _, b in bl),
                          "slope_ms_per_s": round(BacklogWatchdog.slope(bl), 3), "max_wait_ms": mw}
        above = next((t for t, b in bl if b > mw), None)
        warns = g.get("backlog_warnings") or []
        first = next((w for w in warns if above is not None and w >= above - 1.0), None)
        out["warning"] = {"first_above_max_wait_s": None if above is None else round(to_file(above), 1),
                          "first_warning_s": None if first is None else round(to_file(first), 1),
                          "latency_s": None if (above is None or first is None) else round(first - above, 1),
                          "warnings": [round(to_file(w), 1) for w in warns]}
        plug = next((t for t, ac in g.get("power_events", []) if ac), None)
        if plug is not None:
            rec = next((t for t, b in bl if t >= plug and b < 2500), None)
            out["plugin"] = {"plugged_in_s": round(to_file(plug), 1),
                             "recovery_s": None if rec is None else round(rec - plug, 1),
                             "backlog_max_after_recovery_ms": max([b for t, b in bl if rec is not None and t >= rec]
                                                                  or [None]) if rec else None}
    if clip == "pauses":
        pm = json.loads(CLIPS["pauses"][0].with_suffix(".json").read_text())
        placements = [(w.w, w.t0, w.t1, w.guessed, None) for w in words]
        out["pauses"] = pause_metrics(ev, rttm, pm["pauses"], placements, None)
    return out


# ---- verdicts ----------------------------------------------------------------------------------
def ac_wer_mean() -> float | None:
    v = []
    for f in OUT.glob("*.json"):
        try:
            r = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if not isinstance(r, dict):              # e.g. cut-replay.json (a list of rows)
            continue
        if r.get("round") == 2 and r.get("gate") == "ac" and r.get("variant") == "default" \
                and r.get("clip") == "es2004a" and (r.get("wer") or {}).get("wer") is not None:
            v.append(r["wer"]["wer"])
    return round(float(np.mean(v)), 2) if v else None


def checks(rep: dict) -> list:
    sc, g = rep["score"], rep["info"].get("g2b", {})
    a = sc["attribution"]
    bl, wn, nm = rep.get("backlog", {}), rep.get("warning", {}), rep["names"]
    rows = []

    def row(key, check, pass_if, value, ok, unit=""):
        rows.append({"key": key, "check": check, "pass_if": pass_if, "value": value, "unit": unit,
                     "ok": None if ok is None else bool(ok)})
    if rep["clip"] == "pauses":
        base = json.loads((OUT / "pauses-ungated.json").read_text())["pauses"]["post_cut"]
        pc, f = rep["pauses"]["post_cut"], rep["pauses"]["first_word_ref"]
        row("post_cut_acc", "accuracy in the 2 s after each pause (vs pauses-ungated)",
            f">= {base['accuracy'] * 100 - 1:.1f} %", round(pc["accuracy"] * 100, 1),
            pc["accuracy"] >= base["accuracy"] - 0.01, "%")
        row("spurious", "speaker changes after pauses not in the reference (vs pauses-ungated)",
            f"<= {base['spurious_changes']}", pc["spurious_changes"], pc["spurious_changes"] <= base["spurious_changes"])
        row("first_words", "first word after every pause retained", "100 %", f"{f['retained']}/{f['pauses']}",
            f["retained"] == f["pauses"])
        return rows
    lost = sc["dropped_blocks"]
    if rep["gate"] == "ac":
        cl = sc["commit_latency_s"]["from_word_end"].get("p95")
        row("label_p95", "speaker-labelled line p95 (after word end)", "<= 2.5 s", cl, cl is not None and cl <= 2.5, "s")
        row("backlog_p95", "diarizer backlog p95", "<= 2500 ms", bl.get("p95_ms"),
            bl.get("p95_ms") is not None and bl["p95_ms"] <= 2500, "ms")
        row("backlog_trend", "backlog trend over the whole run", "<= 1 ms/s", bl.get("slope_ms_per_s"),
            bl.get("slope_ms_per_s") is not None and bl["slope_ms_per_s"] <= 1.0, "ms/s")
        row("guessed", "words with a guessed speaker", "< 1.0 %", rep["guessed_pct"], rep["guessed_pct"] < 1.0, "%")
        acc = round(a["accuracy"] * 100, 2)
        row("accuracy", "word -> speaker accuracy (SPEAKER_?? counts as wrong)", ">= 99.0 %", acc, acc >= 99.0, "%")
        row("lost", "lost blocks", "0", lost, lost == 0)
        lag = sc["lag_ms"].get("p95")
        row("lag_p95", "engine lag p95", "< 300 ms", lag, lag is not None and lag < 300, "ms")
        if "silence_words" in rep:
            row("noise_words", "words on noise + music", "0", rep["silence_words"], rep["silence_words"] == 0)
        return rows
    # battery
    row("lost", "lost blocks", "0", lost, lost == 0)
    lat = wn.get("latency_s")
    if wn.get("first_above_max_wait_s") is None:
        row("warning", "first warning after the backlog first exceeds max_wait", "<= 30 s (none needed: never above)",
            "never above", True)
    else:
        row("warning", "first warning after the backlog first exceeds max_wait", "<= 30 s",
            "no warning" if lat is None else lat, lat is not None and lat <= 30, "" if lat is None else "s")
    lim = (rep["info"].get("max_backlog_s") or 10.0) * 1000 + 2000
    row("backlog_max", "diarizer backlog max", f"<= {lim:.0f} ms", bl.get("max_ms"),
        bl.get("max_ms") is not None and bl["max_ms"] <= lim, "ms")
    # amendment 7: labels renumber at every diarizer restart, so each block of labels gets its own
    # one-to-one mapping (identical to the plain mapping when there was no restart)
    ab = sc.get("attribution_blocks") or a
    accl = ab.get("accuracy_labelled")
    accl = None if accl is None or accl != accl else round(accl * 100, 2)
    row("accuracy_labelled", f"word -> speaker accuracy on labelled words ({ab.get('blocks', 1)} label "
        "block(s), one-to-one within each)", ">= 97.0 %", accl, accl is not None and accl >= 97.0, "%")
    row("guessed", "words with a guessed speaker", "<= 1.0 %", rep["guessed_pct"], rep["guessed_pct"] <= 1.0, "%")
    row("unknown", "words with an unknown speaker (SPEAKER_??)", "reported", rep["unknown_pct"], None, "%")
    row("wrong_names", "wrong names", "0", nm["wrong_names"], nm["wrong_names"] == 0)
    row("strangers", f"stranger ({STRANGER}) named", "0", nm["strangers_named"], nm["strangers_named"] == 0)
    ref = ac_wer_mean()
    w = (rep.get("wer") or {}).get("wer")
    row("wer", "caption WER vs AC default runs (mean)", "<= AC + 0.5 pt" + (f" = {ref + 0.5:.2f} %" if ref else " (pending)"),
        w, None if ref is None or w is None else w <= ref + 0.5, "%")
    if rep.get("plugin_at_s"):
        p = rep.get("plugin") or {}
        r = p.get("recovery_s")
        row("plugin", "backlog < 2.5 s after plug-in", "within 60 s", "not plugged in" if not p else r,
            r is not None and r <= 60, "s" if r is not None else "")
    return rows


def verdict(rep: dict) -> bool:
    return all(r["ok"] is not False for r in rep["checks"]) and all(r["ok"] is not None for r in rep["checks"]
                                                                    if r["key"] not in ("unknown",))


def markdown(rep: dict) -> str:
    c, sc, g, info = rep["conditions"], rep["score"], rep["info"].get("g2b", {}), rep["info"]
    hw, pw = c.get("hw", {}), c.get("power", {})
    L = [f"# G2b round 2 — `{rep['run']}` ({rep['gate']} gate, variant `{rep['variant']}`, clip `{rep['clip']}`)", "",
         f"Started {c['started']}; mains {c['ac']} → {c.get('ac_end')}; turbo {c.get('turbo')}; {c['power_profile']}; "
         f"wall {rep['wall_s']} s; diarizer pins {g.get('pins', {}).get('diar')}, spinning {g.get('allow_spinning')}, "
         f"session switches {g.get('diar_switches')}", "",
         "| check | pass if | measured | result |", "|---|---|---|---|"]
    for r in rep["checks"]:
        res = "info" if r["ok"] is None and r["key"] == "unknown" else ("PENDING" if r["ok"] is None else
                                                                        ("PASS" if r["ok"] else "FAIL"))
        L.append(f"| {r['check']} | {r['pass_if']} | {r['value']} {r['unit']} | {res} |")
    bl, wn, nm, w = rep.get("backlog", {}), rep.get("warning", {}), rep["names"], rep.get("wer") or {}
    L += ["", "| info | value |", "|---|---|",
          f"| diarizer step p50 / p95 | {info.get('diar_step_ms_p50')} / {info.get('diar_step_ms_p95')} ms "
          f"({info.get('diar_steps')} steps; p95 / 480 ms = "
          f"{None if info.get('diar_step_ms_p95') is None else round(info['diar_step_ms_p95'] / 480, 3)}) |",
          f"| words: guessed / unknown | {rep['guessed_pct']} % / {rep['unknown_pct']} % of {sc['words']} |",
          f"| accuracy all words / labelled words | {round(sc['attribution']['accuracy'] * 100, 2)} % / "
          f"{round((sc['attribution'].get('accuracy_labelled') or float('nan')) * 100, 2)} % |",
          f"| backlog p95 / max / trend | {bl.get('p95_ms')} / {bl.get('max_ms')} ms / {bl.get('slope_ms_per_s')} ms/s |",
          f"| skip-aheads | {len(g.get('jumps', []))} ({g.get('jumped_s')} s); diarizer-caused lost blocks "
          f"{g.get('diar_dropped_blocks')}; names withdrawn {g.get('withdrawals')} times; "
          f"degraded_diarization ended at {g.get('recoveries')} s (still degraded at the end: "
          f"{g.get('degraded_at_end')}) |",
          f"| warnings (file s) | {wn.get('warnings')} (first above max_wait at {wn.get('first_above_max_wait_s')} s) |",
          f"| names shown | {len(nm['shown'])}: wrong {nm['wrong_names']}, stranger {nm['strangers_named']}; "
          f"people named {nm['people_named']} |",
          f"| caption WER | {w.get('wer')} % ({w.get('errors')} / {w.get('ref_words')}) |",
          f"| power events (session s, mains) | {g.get('power_events')} |",
          f"| plug-in | {rep.get('plugin')} |",
          f"| CPU package temp p50 / max | {hw.get('cpu_pkg_temp_c', {}).get('p50')} / {hw.get('cpu_pkg_temp_c', {}).get('max')} °C |",
          f"| P-core clock mean | {hw.get('pcore_mhz', {}).get('mean')} MHz |",
          f"| CPU used: lcf / other processes | {hw.get('lcf_cores')} / {hw.get('other_processes_cores')} cores |",
          f"| package energy / mean power | {pw.get('package_j')} J / {pw.get('package_w_mean')} W |",
          f"| battery used | {c.get('battery_used_wh')} Wh ({(c.get('battery_start') or {}).get('capacity_pct')} → "
          f"{(c.get('battery_end') or {}).get('capacity_pct')} %) |",
          f"| verdict | {'PASS' if verdict(rep) else 'FAIL / PENDING'} |"]
    return "\n".join(L) + "\n"


def reports() -> list[dict]:
    out = []
    for f in sorted(OUT.glob("*.json")):
        try:
            r = json.loads(f.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        if isinstance(r, dict) and r.get("round") == 2 and "score" in r:
            out.append(r)
    return sorted(out, key=lambda r: r["conditions"]["started"])


def rescore() -> None:
    for r in reports():
        log = OUT / f"{r['run']}-clip.jsonl"
        if log.exists():
            ev = M.load_events(str(log))
            t0 = M.audio_t0(ev)
            if r["names"].get("rule") is None:
                r["names_epoch_rule"] = {k: r["names"][k] for k in ("wrong_names", "strangers_named")}
            r["names"] = names_check(ev, str(CLIPS2[r["clip"]][1]), lambda t: t - t0,
                                     r["info"].get("g2b", {}).get("jumps", []))
        r["checks"] = checks(r)
        (OUT / f"{r['run']}.json").write_text(json.dumps(r, indent=1, default=str))
        (OUT / f"{r['run']}.md").write_text(markdown(r))
    summary()


def summary() -> None:
    rows, groups = [], collections.defaultdict(list)
    for r in reports():
        c, hw, pw = r["conditions"], r["conditions"].get("hw", {}), r["conditions"].get("power", {})
        g, info = r["info"].get("g2b", {}), r["info"]
        audio_min = (g.get("audio_s") or 0) / 60
        row = {"run": r["run"], "gate": r["gate"], "variant": r["variant"], "clip": r["clip"], "started": c["started"],
               "mains": c["ac"], "turbo": c.get("turbo"), "temp_c_p50": hw.get("cpu_pkg_temp_c", {}).get("p50"),
               "pcore_mhz": hw.get("pcore_mhz", {}).get("mean"), "step_p50": info.get("diar_step_ms_p50"),
               "step_p95": info.get("diar_step_ms_p95"),
               "label_p95": r["score"]["commit_latency_s"]["from_word_end"].get("p95"),
               "backlog_p95": r.get("backlog", {}).get("p95_ms"), "backlog_max": r.get("backlog", {}).get("max_ms"),
               "backlog_trend": r.get("backlog", {}).get("slope_ms_per_s"), "guessed_pct": r["guessed_pct"],
               "unknown_pct": r["unknown_pct"], "accuracy": round(r["score"]["attribution"]["accuracy"] * 100, 2),
               "accuracy_labelled": round((r["score"]["attribution"].get("accuracy_labelled") or float("nan")) * 100, 2),
               "lost": r["score"]["dropped_blocks"], "warnings": len((r.get("warning") or {}).get("warnings", [])),
               "warning_latency_s": (r.get("warning") or {}).get("latency_s"),
               "wrong_names": r["names"]["wrong_names"], "strangers": r["names"]["strangers_named"],
               "wer": (r.get("wer") or {}).get("wer"), "package_w": pw.get("package_w_mean"),
               "package_j_per_audio_min": None if not pw.get("package_j") or not audio_min
               else round(pw["package_j"] / audio_min, 1),
               "battery_wh": c.get("battery_used_wh"), "recovery_s": (r.get("plugin") or {}).get("recovery_s"),
               "pass": verdict(r)}
        rows.append(row)
        groups[(r["gate"], r["variant"], r["clip"])].append(row)
    configs = {f"{k[0]} / {k[1]} / {k[2]}": {"runs": [x["run"] for x in v], "passing": sum(x["pass"] for x in v),
                                            "verdict": ("PASS" if all(x["pass"] for x in v) else "FAIL")
                                            if len(v) >= 2 or k[0] == "battery" or k[2] != "es2004a"
                                            else "single run: " + ("passes" if v[0]["pass"] else "fails")}
               for k, v in groups.items()}
    (OUT / "summary-r2.json").write_text(json.dumps({"definition": "docs/manual/G2b-gate.md (round 2)",
                                                      "runs": rows, "configurations": configs}, indent=1, default=str))
    cols = list(rows[0]) if rows else []
    L = ["# G2b round 2 — all runs", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    L += ["| " + " | ".join(str(x[c]) for c in cols) + " |" for x in rows]
    L += ["", "| configuration (gate / variant / clip) | runs | passing | verdict |", "|---|---|---|---|"]
    L += [f"| {k} | {', '.join(v['runs'])} | {v['passing']} | {v['verdict']} |" for k, v in configs.items()]
    (OUT / "summary-r2.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def stop_check(run_name: str) -> None:
    """Stop rule (G2b-gate.md): accuracy below its threshold, a pause-clip check failing, or a wrong
    name / stranger named; on battery runs also lost blocks or guessed speakers -> exit 2 (the protocol stops and the trade-off table is reported)."""
    f = OUT / f"{run_name}.json"
    if not f.exists():
        print(f"stop-check: {run_name} has no report (run failed to start?)")
        raise SystemExit(0)
    r = json.loads(f.read_text())
    keys = {"accuracy", "accuracy_labelled", "wrong_names", "strangers", "post_cut_acc", "spurious", "first_words"}
    if r.get("gate") == "battery":           # amendment 4: also lost blocks and guessed speakers
        keys |= {"lost", "guessed"}
    bad = [c for c in r["checks"] if c["key"] in keys and c["ok"] is False]
    if bad:
        print("=== STOP RULE: " + run_name + ": " + "; ".join(f"{c['check']} = {c['value']}" for c in bad), flush=True)
        raise SystemExit(2)
    print(f"stop-check {run_name}: ok", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    ap.add_argument("--variant", choices=sorted(R2_VARIANTS), default="default")
    ap.add_argument("--gate", choices=["ac", "battery"], default="ac")
    ap.add_argument("--clip", choices=sorted(CLIPS2), default="es2004a")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--duration", type=float, default=0)
    ap.add_argument("--cooldown", type=float, default=120)
    ap.add_argument("--no-silence", action="store_true")
    ap.add_argument("--min-start-pct", type=int, default=90)
    ap.add_argument("--turbo", choices=["on", "off"], help="battery: required turbo state at start")
    ap.add_argument("--plugin-at", type=float, default=0, help="battery: prompt to plug in at this many s")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--enrol", action="store_true")
    ap.add_argument("--rescore", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--stop-check", metavar="RUN", help="exit 2 if this run triggers the stop rule")
    a = ap.parse_args()
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("lcf.sources").setLevel(logging.WARNING)
    if a.enrol:
        return enrol()
    if a.rescore:
        return rescore()
    if a.summary:
        return summary()
    if a.stop_check:
        return stop_check(a.stop_check)
    if not a.run:
        ap.error("--run is required")
    if a.gate == "battery":
        a.no_silence = True
    rep = run(a)
    raise SystemExit(0 if verdict(rep) else 1)


if __name__ == "__main__":
    main()
