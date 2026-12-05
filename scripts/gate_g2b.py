"""Milestone G2b gate: the gpu-lite profile on a weaker CPU.

One run = full ES2004a in real time (or the pause-heavy clip) + the 3 min noise / 3 min music clip,
profile gpu-lite, with one combination of the G2b switches. Writes reports/g2b/<run>.json and .md.

  python scripts/gate_g2b.py --variant baseline --run baseline-1
  python scripts/gate_g2b.py --variant all --diar-threads 2 --run all-2threads
  python scripts/gate_g2b.py --variant all --set diar.chunk_len=12 --run chunk-12
  python scripts/gate_g2b.py --variant all --clip pauses --run pauses-gated
  python scripts/gate_g2b.py --summary            # rebuild reports/g2b/summary.{json,md}

Variants (each switch alone, then together):
  baseline    today's gpu-lite: no gating, no pinning, ONNX Runtime spinning on, fixed 2.5 s wait
  vad-gate    + pause gating only
  pin-nospin  + diarizer on performance cores, spinning off
  pin-spin    + diarizer on performance cores, spinning on
  pin-other   + speech-model / speaker threads off the diarizer's cores only (experimental)
  adaptive    + max_wait from measured lag and the backlog watchdog only
  all         gating + diarizer pinning (no spinning) + adaptive wait (not pin-other)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lcf.bench import gates, metrics as M  # noqa: E402
from lcf.config import load_settings  # noqa: E402

OUT = ROOT / "reports" / "g2b"
CLIPS = {
    "es2004a": (ROOT / "testdata/ES2004a.Mix-Headset.wav", ROOT / "testdata/ES2004a.rttm"),
    "pauses": (ROOT / "testdata/pauses_es2004a.wav", ROOT / "testdata/pauses_es2004a.rttm"),
}
SILENCE = ROOT / "testdata/silence_music.wav"
OFF = {"diar": {"vad_gate": "off", "pin_cores": "off", "allow_spinning": "on"},
       "fusion": {"adaptive_wait": "off"}, "engine": {"pin_other_threads": "off"}}
VARIANTS = {
    "baseline": {},
    "vad-gate": {"diar": {"vad_gate": "on"}},
    "pin-nospin": {"diar": {"pin_cores": "on", "allow_spinning": "off"}},
    "pin-spin": {"diar": {"pin_cores": "on", "allow_spinning": "on"}},
    "pin-other": {"engine": {"pin_other_threads": "on"}},
    "adaptive": {"fusion": {"adaptive_wait": "on"}},
    "all": {"diar": {"vad_gate": "on", "pin_cores": "on", "allow_spinning": "off"},
            "fusion": {"adaptive_wait": "on"}},
}
GATE = [  # (key, check, threshold text)
    ("step_rtf", "diarizer step p95 / step length (capacity proxy)", "< 0.833 (= 0.40 s per 0.48 s)"),
    ("guessed", "words with a guessed speaker", "< 1.0 %"),
    ("accuracy", "word -> speaker accuracy", ">= 99.0 %"),
    ("label_p95", "speaker-labelled line p95 (after word end)", "<= 2.5 s"),
    ("lag_p95", "engine lag p95", "< 300 ms"),
    ("lost", "lost blocks", "0"),
    ("noise_words", "words on noise + music", "0"),
    ("skip_words", "words overlapping skipped pauses", "0"),
]


def merge(a: dict, b: dict) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in a.items()}
    for k, v in b.items():
        out[k] = merge(out.get(k, {}), v) if isinstance(v, dict) else v
    return out


def parse_set(items: list[str]) -> dict:
    out: dict = {}
    for it in items:
        key, _, val = it.partition("=")
        try:
            v = json.loads(val)
        except json.JSONDecodeError:
            v = val
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = v
    return out


# ---- conditions -----------------------------------------------------------------------------
def on_ac() -> bool | None:
    vals = []
    for p in Path("/sys/class/power_supply").glob("*/online"):
        try:
            vals.append(p.read_text().strip() == "1")
        except OSError:
            pass
    return any(vals) if vals else None


def battery() -> dict:
    """Charge state of the first battery (energy in Wh) or {}."""
    for b in sorted(Path("/sys/class/power_supply").glob("BAT*")):
        try:
            r = lambda f: (b / f).read_text().strip()  # noqa: E731
            return {"status": r("status"), "capacity_pct": int(r("capacity")),
                    "energy_wh": int(r("energy_now")) / 1e6, "full_wh": int(r("energy_full")) / 1e6}
        except (OSError, ValueError):
            continue
    return {}


def watch_battery(min_pct: int) -> None:
    """Abort the run (exit code 3) if the battery falls below min_pct while unplugged."""
    import os

    def loop():
        while True:
            time.sleep(10)
            b = battery()
            if b and on_ac() is False and b["capacity_pct"] < min_pct:
                print(f"battery at {b['capacity_pct']} % (< {min_pct} %): aborting this run", flush=True)
                os._exit(3)
    threading.Thread(target=loop, daemon=True).start()


def power_profile() -> str | None:
    """powerprofilesctl if it runs, else the firmware platform profile; plus governor / EPP."""
    parts = []
    try:
        r = subprocess.run(["powerprofilesctl", "get"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and r.stdout.strip():
            parts.append(f"ppd={r.stdout.strip()}")
    except (OSError, subprocess.SubprocessError):
        pass
    for name, path in (("platform", "/sys/firmware/acpi/platform_profile"),
                       ("governor", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
                       ("epp", "/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference")):
        try:
            parts.append(f"{name}={Path(path).read_text().strip()}")
        except OSError:
            pass
    return " ".join(parts) or None


def gpu_apps() -> list[str]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout
        apps = []
        for ln in out.splitlines():           # ignore the desktop's own few-MiB processes
            f = [x.strip() for x in ln.split(",")]
            if len(f) == 3 and f[2].split()[0].isdigit() and int(f[2].split()[0]) >= 100:
                apps.append(ln.strip())
        return apps
    except (OSError, subprocess.SubprocessError):
        return []


def _pkg_temp_path() -> Path | None:
    for hw in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (hw / "name").read_text().strip() != "coretemp":
                continue
        except OSError:
            continue
        for lab in hw.glob("temp*_label"):
            if lab.read_text().strip().startswith("Package"):
                return lab.with_name(lab.name.replace("_label", "_input"))
    return None


def cpu_jiffies() -> tuple[int, int]:
    """(busy jiffies of the whole machine, jiffies of this process incl. its threads)."""
    f = [int(x) for x in Path("/proc/stat").read_text().split("\n")[0].split()[1:]]
    busy = sum(f) - f[3] - (f[4] if len(f) > 4 else 0)          # minus idle and iowait
    st = Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()
    return busy, int(st[11]) + int(st[12])


class HwSampler(threading.Thread):
    """CPU package temperature and mean performance-core clock, once a second."""

    def __init__(self, perf: list[int]) -> None:
        super().__init__(daemon=True)
        self.perf, self.temp_path = perf, _pkg_temp_path()
        self.temps: list[float] = []
        self.freqs: list[float] = []
        self._stop = threading.Event()
        self._j0, self._t0 = cpu_jiffies(), time.monotonic()

    @staticmethod
    def _throttle() -> int:
        n = 0
        for c in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/thermal_throttle/package_throttle_count"):
            try:
                n += int(c.read_text())
            except (OSError, ValueError):
                pass
        return n

    def run(self) -> None:
        self.series: list = []                    # (s, temp C, P-core MHz, throttle events, other cores)
        t0, thr, jif = time.monotonic(), self._throttle(), cpu_jiffies()
        import os
        hz = os.sysconf("SC_CLK_TCK")
        while not self._stop.wait(1.0):
            thr1, jif1 = self._throttle(), cpu_jiffies()
            other = ((jif1[0] - jif[0]) - (jif1[1] - jif[1])) / hz
            self.series.append([round(time.monotonic() - t0, 1), None, None, thr1 - thr, round(other, 2)])
            thr, jif = thr1, jif1
            if self.temp_path is not None:
                try:
                    self.temps.append(int(self.temp_path.read_text()) / 1000)
                    self.series[-1][1] = self.temps[-1]
                except OSError:
                    pass
            f = []
            for c in self.perf:
                try:
                    f.append(int(Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read_text()) / 1000)
                except OSError:
                    pass
            if f:
                self.freqs.append(float(np.mean(f)))
                self.series[-1][2] = round(self.freqs[-1])

    def stop(self) -> dict:
        self._stop.set()
        s = lambda v: M._summary(v) if v else {"n": 0}  # noqa: E731
        import os
        (b1, m1), dt = cpu_jiffies(), time.monotonic() - self._t0
        hz = os.sysconf("SC_CLK_TCK")
        return {"cpu_pkg_temp_c": s(self.temps), "pcore_mhz": s(self.freqs),
                "lcf_cores": round((m1 - self._j0[1]) / hz / dt, 2),
                "other_processes_cores": round(((b1 - self._j0[0]) - (m1 - self._j0[1])) / hz / dt, 2),
                "series_cols": ["s", "temp_c", "pcore_mhz", "pkg_throttle_events", "other_cores"],
                "series": getattr(self, "series", [])}


# ---- word-level hooks (harness only) --------------------------------------------------------
def record_placements() -> list:
    """Wrap the fusion's word placement to record (word, t0, t1, guessed) for every word."""
    from lcf.fusion import state
    rec: list = []
    orig = state.FusionStream._place

    def _place(self, pw, spk_idx, conf, guessed, overlap=False):
        if not self.local:
            rec.append((pw.w.w, pw.w.t0, pw.w.t1, guessed, spk_idx))
        return orig(self, pw, spk_idx, conf, guessed, overlap)
    state.FusionStream._place = _place
    return rec


# ---- pause clip scoring ---------------------------------------------------------------------
def pause_metrics(events, rttm, pauses, placements, ref_run: dict | None) -> dict:
    """Retention of the first word after each pause, accuracy / spurious speaker changes in the
    first 2 s after each pause. `pauses` are (start, end) in file seconds."""
    turns = M.read_rttm(rttm)
    t0 = M.audio_t0(events)
    to_file = lambda t: t - t0  # noqa: E731
    words = M.final_words(events)
    att = M.attribution(words, turns, to_file)
    mapping = att["mapping"]
    guessed_at = {(w, round(a, 2)): g for w, a, _, g, _ in placements}
    first_words, post = [], {"scored": 0, "correct": 0, "hyp_changes": 0, "spurious_changes": 0}
    for p0, p1 in pauses:
        after = [w for w in words if p1 - 0.2 <= to_file(w.t0) < p1 + 2.0]
        if after:
            w = after[0]
            first_words.append({"pause_end": p1, "w": w.w, "t": round(to_file(w.t0), 2), "speaker": w.speaker,
                                "guessed": guessed_at.get((w.w, round(w.t0, 2)))})
        before = [w for w in words if to_file(w.t1) <= p0 + 0.05]
        prev = before[-1] if before else None
        for w in after:
            refs = M.ref_speakers_at(turns, to_file(w.t0), to_file(w.t1))
            if len(refs) == 1:
                post["scored"] += 1
                post["correct"] += int(mapping.get(w.speaker) == refs[0])
            if prev is not None:
                rp = M.ref_speakers_at(turns, to_file(prev.t0), to_file(prev.t1))
                hyp_change = prev.speaker != w.speaker
                ref_change = len(rp) == 1 and len(refs) == 1 and rp[0] != refs[0]
                post["hyp_changes"] += int(hyp_change)
                post["spurious_changes"] += int(hyp_change and not ref_change)
            prev = w
    post["accuracy"] = round(post["correct"] / max(post["scored"], 1), 4)
    out = {"pauses": len(pauses), "first_words": first_words, "post_cut": post, "attribution": att}
    # G2b-gate.md item 4: every pause, against the reference's first speech onset after it
    have_guess = bool(placements)
    ret = []
    for p0, p1 in pauses:
        onsets = sorted(t.t0 for t in turns if t.t0 >= p1 - 0.05)
        if not onsets:
            continue
        on = onsets[0]
        cand = [w for w in words if on - 0.5 <= to_file(w.t0) <= on + 2.0]      # Amendment 1
        w = cand[0] if cand else None
        g = guessed_at.get((w.w, round(w.t0, 2))) if w is not None else None
        ok = w is not None and w.speaker != "SPEAKER_??" and (g is False or (g is None and not have_guess))
        ret.append({"pause_end": p1, "ref_onset": round(on, 2), "word": w.w if w else None,
                    "t": round(to_file(w.t0), 2) if w else None, "speaker": w.speaker if w else None,
                    "guessed": g, "ok": ok})
    # Amendment 1: count only pauses where the ungated baseline run has a word in the window
    base = OUT / "pauses-ungated.json"
    counted = None
    if base.exists():
        brows = json.loads(base.read_text()).get("pauses", {}).get("first_word_ref", {}).get("rows", [])
        counted = {round(r["ref_onset"], 2) for r in brows if r.get("word")}
    for r in ret:
        r["counted"] = counted is None or r["ref_onset"] in counted
    use = [r for r in ret if r["counted"]]
    out["first_word_ref"] = {"retained": sum(r["ok"] for r in use), "pauses": len(use),
                             "not_counted": [r["ref_onset"] for r in ret if not r["counted"]],
                             "guess_flag_known": have_guess, "rows": ret}
    if ref_run is not None:                      # match first words to the ungated run by time + text
        kept = 0
        mine = [(w.w, to_file(w.t0), w.speaker) for w in words]
        for fw in ref_run["first_words"]:
            m = [x for x in mine if x[0] == fw["w"] and abs(x[1] - fw["t"]) <= 0.3]
            ok = bool(m) and m[0][2] != "SPEAKER_??" and \
                not guessed_at.get((fw["w"], round(m[0][1] + t0, 2)), False)
            kept += int(ok)
        out["first_words_retained"] = kept
        out["first_words_expected"] = len(ref_run["first_words"])
    return out


# ---- one run --------------------------------------------------------------------------------
def run(a) -> dict:
    from lcf import cpu_topology, engine as E
    OUT.mkdir(parents=True, exist_ok=True)
    over = merge(OFF, VARIANTS[a.variant])
    over = merge(over, parse_set(a.set))
    over = merge(over, {"runtime": {"profile": "gpu-lite"}})
    if a.diar_threads:
        E.CPU_DIAR_THREADS = a.diar_threads          # gpu-lite raises diar threads to this
        over = merge(over, {"diar": {"num_threads": a.diar_threads}})
    s = load_settings(**over)
    cond = {"ac": on_ac(), "power_profile": power_profile(), "gpu_apps_before": gpu_apps(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if a.battery:
        b = battery()
        if cond["ac"] is not False:
            raise SystemExit("battery run: unplug the charger first")
        if a.min_start_pct and b.get("capacity_pct", 0) < a.min_start_pct:
            raise SystemExit(f"battery run: charge {b.get('capacity_pct')} % < {a.min_start_pct} % required at start")
        watch_battery(20)
    elif cond["ac"] is False and not a.allow_battery:
        raise SystemExit("not on AC power: plug in (or --allow-battery)")
    if cond["gpu_apps_before"] and not a.force:
        raise SystemExit(f"GPU in use by {cond['gpu_apps_before']}; not starting (--force to override)")
    if a.cooldown:
        print(f"cooldown {a.cooldown} s ...", flush=True)
        time.sleep(a.cooldown)
    split = cpu_topology.perf_and_other_cpus()
    hw = HwSampler(split[0] if split else [])
    hw.start()
    placements = record_placements()
    clip, rttm = CLIPS[a.clip]
    log = OUT / f"{a.run}-clip.jsonl"
    t_start = time.monotonic()
    cond["battery_start"] = battery()
    ev, info = gates.run_engine_on_file(s, str(clip), str(log), 1.0, None, a.duration or None)
    wall = time.monotonic() - t_start
    cond["hw"] = hw.stop()
    cond["battery_end"] = battery()
    cond["ac_end"] = on_ac()
    b0, b1 = cond["battery_start"], cond["battery_end"]
    if b0 and b1 and cond["ac"] is False:
        cond["battery_used_wh"] = round(b0["energy_wh"] - b1["energy_wh"], 2)
        cond["battery_avg_w"] = round(cond["battery_used_wh"] * 3600 / wall, 1)
    sc = gates.score_clip(ev, str(rttm), None)
    rep: dict = {"run": a.run, "variant": a.variant, "clip": a.clip, "set": a.set, "conditions": cond,
                 "step_len_ms": s.diar.chunk_len * 80, "gate_definition": "docs/manual/G2b-gate.md",
                 "wall_s": round(wall, 1), "info": info, "score": sc}
    if not a.no_silence:
        slog = OUT / f"{a.run}-silence.jsonl"
        sev, sinfo = gates.run_engine_on_file(s, str(SILENCE), str(slog), 0.0, None, None)
        sil = M.final_words(sev)
        rep["silence_words"] = len(sil)
        rep["silence_info"] = {k: v for k, v in sinfo.items() if k != "g2b"}
        rep["silence_g2b"] = {k: v for k, v in sinfo.get("g2b", {}).items() if k != "skips"}
    if a.clip == "pauses":
        pmeta = json.loads(clip.with_suffix(".json").read_text())
        ref = None
        if a.ref_run:
            ref = json.loads((OUT / f"{a.ref_run}.json").read_text()).get("pauses")
        rep["pauses"] = pause_metrics(ev, str(rttm), pmeta["pauses"], placements, ref)
        rep["pauses"]["speech_density"] = pmeta["speech_density"]
        rep["placements"] = [(w, round(t0, 3), round(t1, 3), g) for w, t0, t1, g, _ in placements]
    rep["checks"] = checks(rep)
    (OUT / f"{a.run}.json").write_text(json.dumps(rep, indent=1, default=str))
    (OUT / f"{a.run}.md").write_text(markdown(rep))
    print(markdown(rep))
    return rep


def checks(rep: dict) -> list:
    info, sc, g = rep["info"], rep["score"], rep["info"].get("g2b", {})
    a = sc["attribution"]
    cl = sc["commit_latency_s"]["from_word_end"]
    vals = {
        "step_rtf": (None if info.get("diar_step_ms_p95") is None else
                     round(info["diar_step_ms_p95"] / step_len_ms(rep), 3), lambda v: v is not None and v < 0.833, ""),
        "guessed": (round(sc["guessed_share"] * 100, 2), lambda v: v < 1.0, "%"),
        "accuracy": (round(a["accuracy"] * 100, 2), lambda v: v >= 99.0, "%"),
        "label_p95": (cl.get("p95"), lambda v: v is not None and v <= 2.5, "s"),
        "lag_p95": (sc["lag_ms"].get("p95"), lambda v: v is not None and v < 300, "ms"),
        "lost": (sc["dropped_blocks"], lambda v: v == 0, ""),
        "noise_words": (rep.get("silence_words"), lambda v: v == 0, ""),
        "skip_words": (g.get("words_overlapping_diar_skip", 0), lambda v: v == 0, ""),
    }
    rows = []
    for key, name, thr in GATE:
        v, ok, unit = vals[key]
        if key == "noise_words" and v is None:
            continue
        rows.append({"key": key, "check": name, "pass_if": thr, "value": v, "unit": unit, "ok": bool(ok(v))})
    p = rep.get("pauses")
    base = OUT / "pauses-ungated.json"
    if p and rep.get("run") != "pauses-ungated" and base.exists():
        bp = json.loads(base.read_text())["pauses"]["post_cut"]
        pc = p["post_cut"]
        rows.append({"key": "post_cut_acc", "check": "accuracy in the 2 s after each pause (vs pauses-ungated)",
                     "pass_if": f">= {bp['accuracy'] * 100 - 1:.1f} %", "value": round(pc["accuracy"] * 100, 1),
                     "unit": "%", "ok": pc["accuracy"] >= bp["accuracy"] - 0.01})
        rows.append({"key": "spurious", "check": "speaker changes after pauses not in the reference (vs pauses-ungated)",
                     "pass_if": f"<= {bp['spurious_changes']}", "value": pc["spurious_changes"], "unit": "",
                     "ok": pc["spurious_changes"] <= bp["spurious_changes"]})
    if p and "first_word_ref" in p:
        f = p["first_word_ref"]
        rows.append({"key": "first_words", "check": "first word after every pause retained (reference onsets)",
                     "pass_if": "100 %", "value": f"{f['retained']}/{f['pauses']}"
                     + ("" if f["guess_flag_known"] else " (guess flag not recorded)"), "unit": "",
                     "ok": f["retained"] == f["pauses"]})
    return rows


def step_len_ms(rep: dict) -> float:
    if rep.get("step_len_ms"):
        return rep["step_len_ms"]
    for x in rep.get("set") or []:
        if x.startswith("diar.chunk_len="):
            return int(x.split("=")[1]) * 80
    return 480.0


def markdown(rep: dict) -> str:
    info, sc, g = rep["info"], rep["score"], rep["info"].get("g2b", {})
    c = rep["conditions"]
    L = [f"# G2b run `{rep['run']}` — variant `{rep['variant']}`, clip `{rep['clip']}`"
         + (f", set {rep['set']}" if rep["set"] else ""), "",
         f"Started {c['started']}; AC {c['ac']}; power profile {c['power_profile']}; wall {rep['wall_s']} s; "
         f"diarizer threads {g.get('diar_threads')}, spinning {g.get('allow_spinning')}, pins {g.get('pins', {}).get('diar')}"
         f" / other {g.get('pins', {}).get('other')}", "",
         "| check | pass if | measured | result |", "|---|---|---|---|"]
    for r in rep["checks"]:
        L.append(f"| {r['check']} | {r['pass_if']} | {r['value']} {r['unit']} | {'PASS' if r['ok'] else 'FAIL'} |")
    hw = c.get("hw", {})
    L += ["", "| info | value |", "|---|---|",
          f"| diarizer step p50 / p95 | {info.get('diar_step_ms_p50')} / {info.get('diar_step_ms_p95')} ms over {info.get('diar_steps')} steps |",
          f"| guessed words | {sc['guessed_words']} of {sc['words']} ({sc['guessed_share'] * 100:.2f} %) |",
          f"| steps skipped | {g.get('steps_skipped', 0)} ({g.get('skipped_s', 0)} s of {g.get('audio_s')} s, {g.get('skip_runs', 0)} pauses) |",
          f"| words / ms overlapping skipped pauses, guesses there | {g.get('words_overlapping_diar_skip')} / {g.get('word_ms_overlapping_diar_skip')} / {g.get('guesses_caused_by_diar_skip')} |",
          f"| diarizer output lag p50 / p95 | {g.get('lag_ms', {}).get('p50')} / {g.get('lag_ms', {}).get('p95')} ms |",
          f"| coverage staleness p50 / p95 (adaptive-wait input) | {g.get('staleness_ms', {}).get('p50')} / {g.get('staleness_ms', {}).get('p95')} ms |",
          f"| backlog p50 / p95 / max | {g.get('backlog_ms', {}).get('p50')} / {g.get('backlog_ms', {}).get('p95')} / {g.get('backlog_ms', {}).get('max')} ms |",
          f"| backlog trend, last 5 min | {g.get('backlog_slope_last5min_ms_per_s')} ms/s |",
          f"| periods above max_wait | {g.get('above_max_wait')} |",
          f"| max_wait over time | {g.get('max_wait_ms_series')} |",
          f"| backlog warnings | {len(g.get('backlog_warnings', []))} |",
          f"| peak GPU / RAM | {info.get('peak_vram_mb')} MB / {info.get('peak_rss_mb')} MB |",
          f"| CPU package temp p50 / max | {hw.get('cpu_pkg_temp_c', {}).get('p50')} / {hw.get('cpu_pkg_temp_c', {}).get('max')} °C |",
          f"| P-core clock mean | {hw.get('pcore_mhz', {}).get('mean')} MHz |",
          f"| CPU used: lcf / other processes | {hw.get('lcf_cores')} / {hw.get('other_processes_cores')} cores |"]
    p = rep.get("pauses")
    if p:
        pc = p["post_cut"]
        L += [f"| pause clip: speech density | {p['speech_density']} |",
              f"| pause clip: post-cut accuracy (first 2 s) | {pc['accuracy'] * 100:.1f} % of {pc['scored']} words |",
              f"| pause clip: speaker changes after cuts / not in reference | {pc['hyp_changes']} / {pc['spurious_changes']} |"]
    if info.get("errors"):
        L += ["", f"ERRORS: {info['errors']}"]
    return "\n".join(L) + "\n"


def rescore() -> None:
    """Recompute every report's checks under docs/manual/G2b-gate.md (keeps the measurements)."""
    files = sorted(OUT.glob("*.json"), key=lambda f: f.name != "pauses-ungated.json")
    for f in files:
        r = json.loads(f.read_text())
        if "checks" not in r or "score" not in r:
            continue
        if r.get("clip") == "pauses":
            ev = M.load_events(str(OUT / f"{r['run']}-clip.jsonl"))
            pm = json.loads(CLIPS["pauses"][0].with_suffix(".json").read_text())
            placements = [(w, t0, t1, g, None) for w, t0, t1, g in r.get("placements", [])]
            old = r["pauses"]
            r["pauses"] = pause_metrics(ev, str(CLIPS["pauses"][1]), pm["pauses"], placements, None)
            r["pauses"]["speech_density"] = old.get("speech_density")
        r["checks"] = checks(r)
        r["gate_definition"] = "docs/manual/G2b-gate.md"
        f.write_text(json.dumps(r, indent=1, default=str))
        (OUT / f"{r['run']}.md").write_text(markdown(r))
    summary()


def config_of(row: dict) -> str:
    """Runs of the same configuration (variant + extra settings + thread count + power source)."""
    extra = ",".join(row["set"] or [])
    return row["variant"] + (f"[{extra}]" if extra else "") + \
        (f"@{row['diar_threads']}t" if row.get("diar_threads") not in (None, 4) else "") + \
        ("@battery" if row.get("ac") is False else "") + ("@pauses" if row["clip"] == "pauses" else "")


# ---- summary --------------------------------------------------------------------------------
def summary() -> None:
    rows = []
    for f in sorted(OUT.glob("*.json")):
        if f.name in ("summary.json",) or f.name.startswith(("ami", "gate4a", "openvino", "pause-clip")):
            continue
        r = json.loads(f.read_text())
        if "checks" not in r:
            continue
        g = r["info"].get("g2b", {})
        hw = r["conditions"].get("hw", {})
        row = {"run": r["run"], "variant": r["variant"], "clip": r["clip"], "set": r["set"],
               "started": r["conditions"]["started"], "ac": r["conditions"]["ac"],
               "power_profile": r["conditions"]["power_profile"],
               "temp_c_p50": hw.get("cpu_pkg_temp_c", {}).get("p50"),
               "pcore_mhz_mean": hw.get("pcore_mhz", {}).get("mean"),
               "other_cores": hw.get("other_processes_cores"), "lcf_cores": hw.get("lcf_cores"),
               "battery_wh": r["conditions"].get("battery_used_wh"),
               "diar_threads": g.get("diar_threads"),
               **{c["key"]: c["value"] for c in r["checks"]},
               "all_pass": all(c["ok"] for c in r["checks"]),
               "step_p50": r["info"].get("diar_step_ms_p50"), "step_p95": r["info"].get("diar_step_ms_p95"),
               "steps_skipped": g.get("steps_skipped", 0), "skipped_s": g.get("skipped_s", 0),
               "lag_p95_ms": g.get("lag_ms", {}).get("p95"),
               "staleness_p95_ms": g.get("staleness_ms", {}).get("p95"),
               "backlog_p50_ms": g.get("backlog_ms", {}).get("p50"),
               "backlog_p95_ms": g.get("backlog_ms", {}).get("p95"),
               "backlog_max_ms": g.get("backlog_ms", {}).get("max"),
               "backlog_slope_5min": g.get("backlog_slope_last5min_ms_per_s"),
               "above_max_wait": g.get("above_max_wait"),
               "max_wait_final_ms": g.get("max_wait_final_ms"),
               "warnings": len(g.get("backlog_warnings", [])),
               "peak_vram_mb": r["info"].get("peak_vram_mb")}
        if r.get("pauses"):
            p = r["pauses"]
            row.update(post_cut_acc=p["post_cut"]["accuracy"], spurious_changes=p["post_cut"]["spurious_changes"],
                       speech_density=p.get("speech_density"))
        rows.append(row)
    rows.sort(key=lambda x: x["started"])
    configs: dict = {}
    for r in rows:
        configs.setdefault(config_of(r), []).append(r)
    verdicts = {c: {"runs": [r["run"] for r in rs], "passed_runs": sum(r["all_pass"] for r in rs),
                    "verdict": ("PASS" if all(r["all_pass"] for r in rs) else "FAIL") if len(rs) >= 2
                    else ("single-run result: " + ("all checks pass" if rs[0]["all_pass"] else "fails"))}
                for c, rs in configs.items()}
    (OUT / "summary.json").write_text(json.dumps({"definition": "docs/manual/G2b-gate.md", "runs": rows,
                                                   "configurations": verdicts}, indent=1, default=str))
    cols = ["run", "temp_c_p50", "pcore_mhz_mean", "other_cores", "battery_wh", "step_p50", "step_p95", "step_rtf", "guessed", "accuracy", "label_p95",
            "lag_p95", "lost", "noise_words", "skip_words", "steps_skipped", "staleness_p95_ms", "backlog_p95_ms",
            "backlog_max_ms", "warnings", "max_wait_final_ms", "all_pass"]
    L = ["# G2b runs (in run order)", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        L.append("| " + " | ".join(str(r.get(k, "")) for k in cols) + " |")
    L += ["", "## Configurations (pass = every run passes, at least 2 runs; docs/manual/G2b-gate.md)", "",
          "| configuration | runs | runs passing | verdict |", "|---|---|---|---|"]
    for c, v in verdicts.items():
        L.append(f"| {c} | {', '.join(v['runs'])} | {v['passed_runs']} | {v['verdict']} |")
    (OUT / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="all")
    ap.add_argument("--run", help="run name (report file name)")
    ap.add_argument("--clip", choices=sorted(CLIPS), default="es2004a")
    ap.add_argument("--diar-threads", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], help="extra setting, e.g. diar.chunk_len=12")
    ap.add_argument("--ref-run", help="pause clip: the ungated run to compare first words with")
    ap.add_argument("--cooldown", type=int, default=120, help="seconds idle before the run")
    ap.add_argument("--no-silence", action="store_true")
    ap.add_argument("--duration", type=float, default=0, help="only the first N s (smoke tests; not a gate run)")
    ap.add_argument("--allow-battery", action="store_true")
    ap.add_argument("--battery", action="store_true", help="battery test: must be unplugged; aborts below 20 %%")
    ap.add_argument("--min-start-pct", type=int, default=0, help="battery test: required charge at start")
    ap.add_argument("--rescore", action="store_true", help="recompute checks of every report (G2b-gate.md)")
    ap.add_argument("--force", action="store_true", help="start even if the GPU is in use")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.rescore:
        rescore()
        return
    if a.summary:
        summary()
        return
    a.run = a.run or a.variant
    rep = run(a)
    raise SystemExit(0 if all(c["ok"] for c in rep["checks"]) else 1)


if __name__ == "__main__":
    main()
