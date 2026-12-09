"""Sure-labels gate runner (docs/manual/sure-labels-gate.md): max-speed replays, scored as
wrong rate among labelled words and unlabelled share.

  python scripts/sure_gate.py --set tune --variant baseline         # AMI tuning half
  python scripts/sure_gate.py --set relay-tune --variant baseline   # more-than-4-voices, tuning
  python scripts/sure_gate.py --set tune --variant cut --cut 0.8
  python scripts/sure_gate.py --summary                              # -> reports/sure/summary.{json,md}

Profile gpu, empty temporary voice store, raw event logs in reports/sure/raw/ (not committed).
Every committed word carries its speaker share, so each run is also re-scored offline at the
candidate cut-offs (word level: a word counts as unlabelled when its share is below the cut-off).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lcf.bench import gates, metrics as M  # noqa: E402
from lcf.config import load_settings  # noqa: E402
from lcf.events import Commit, Relabel  # noqa: E402

AMI = Path.home() / ".cache/lcf/ami"
RELAY = Path.home() / ".cache/lcf/relay"
OUT = ROOT / "reports" / "sure"
SETS = {
    "tune": ["EN2002a", "EN2002b", "ES2004a", "ES2004b", "IS1009a", "IS1009b", "TS3003a", "TS3003b"],
    "test": ["EN2002c", "EN2002d", "ES2004c", "ES2004d", "IS1009c", "IS1009d", "TS3003c", "TS3003d"],
    "relay-tune": ["EN2002a+IS1009a", "ES2004a+TS3003a"],
    "relay-test": ["EN2002c+IS1009c", "ES2004c+TS3003c"],
}
CUTS = [0.6, 0.7, 0.8, 0.85, 0.9, 0.95]
VOICE = (0.5, 0.05)
EXTRA: list[str] = []                             # extra [fusion] settings (amendment 2 switches)                               # voice_min, voice_margin for --variant voice/both
GRID_MIN = [0.3, 0.4, 0.5, 0.6, 0.7]
GRID_MARGIN = [0.0, 0.05, 0.1, 0.2]
PROFILE = "gpu"


def files(item: str) -> tuple[Path, Path]:
    d = RELAY if "+" in item else AMI
    return d / f"{item}.wav", d / f"{item}.rttm"


def settings(variant: str, cut: float):
    over: dict = {"runtime": {"profile": PROFILE}}
    if variant in ("cut", "both"):
        over["fusion"] = {"sure_share": cut}
    if variant in ("voice", "both", "voice-sweep"):
        over.setdefault("fusion", {})["voice_check"] = "on"
    if variant in ("voice", "both"):
        over["fusion"].update(voice_min=VOICE[0], voice_margin=VOICE[1])
    if variant == "voice-sweep":                 # every line passes; its similarities are recorded
        over["fusion"].update(voice_min=-2.0, voice_margin=-3.0)
    for kv in EXTRA:                              # --fusion key=value
        k, val = kv.split("=", 1)
        over.setdefault("fusion", {})[k] = float(val) if val.replace(".", "", 1).isdigit() else val
    s = load_settings(**over)
    s.server.sessions_db = str(Path(tempfile.mkdtemp(prefix="lcf-sure-voices-")) / "voices.db")  # never the user's
    return s


def shown_words(events: list) -> list[tuple]:
    """(t0, t1, shown speaker, share or None) of the final version of every committed word."""
    last: dict[str, Commit] = {}
    relabelled: set[str] = set()
    for e in events:
        if isinstance(e, Commit):
            last[e.seg_id] = e
        elif isinstance(e, Relabel):
            for sid in e.seg_ids:
                if sid in last:
                    last[sid] = last[sid].model_copy(update={"speaker": e.new_speaker})
                    relabelled.add(sid)
    out = []
    for sid, c in last.items():
        for w in c.words:
            spk = M.UNKNOWN if (w.unknown or w.unsure) else c.speaker
            out.append((w.t0, w.t1, spk, None if sid in relabelled else w.share, c.voice))
    return sorted(out)


def score(words: list[tuple], rttm: Path, t0: float) -> dict:
    turns = M.read_rttm(str(rttm))
    fw = [M.FinalWord("", a, b, spk, "", 0.0, False, spk == M.UNKNOWN) for a, b, spk, *_ in words]
    at = M.attribution(fw, turns, lambda t: t - t0)
    n, unk = at["words_scored"], at["words_unknown"]
    lab = n - unk
    wrong = round(lab - at["accuracy_labelled"] * lab) if lab else 0
    return {"scored": n, "labelled": lab, "wrong": wrong, "unlabelled": unk,
            "wrong_pct": round(100 * wrong / lab, 3) if lab else None,
            "unlabelled_pct": round(100 * unk / n, 2) if n else None,
            "hyp_speakers": len(at["hyp_speakers"]), "ref_speakers": len(at["ref_speakers"])}


def at_cut(words: list[tuple], cut: float, vmin: float | None = None, vmargin: float | None = None) -> list[tuple]:
    """Re-score: a word keeps its speaker if its share >= cut (0 = no cut-off) and, when vmin is
    given, its line passes the voice check at (vmin, vmargin) (unchecked lines pass)."""
    out = []
    for a, b, spk, s, v in words:
        ok = spk != M.UNKNOWN and (cut <= 0 or (s is not None and s >= cut))
        if ok and vmin is not None and v and v.get("checked"):
            ok = v["own"] >= vmin and v["own"] - v["next"] >= vmargin
        out.append((a, b, spk if ok else M.UNKNOWN, s, v))
    return out


def totals(rows: dict) -> dict:
    lab = sum(r["labelled"] for r in rows.values())
    n = sum(r["scored"] for r in rows.values())
    wrong = sum(r["wrong"] for r in rows.values())
    unl = sum(r["unlabelled"] for r in rows.values())
    return {"scored": n, "labelled": lab, "wrong": wrong, "unlabelled": unl,
            "wrong_pct": round(100 * wrong / lab, 3) if lab else None,
            "unlabelled_pct": round(100 * unl / n, 2) if n else None}


def run(a) -> None:
    tag = f"{a.set}-{a.variant}" + (f"-{a.cut:g}" if a.variant in ("cut", "both") else "") + \
        (f"-v{VOICE[0]:g}-{VOICE[1]:g}" if a.variant in ("voice", "both") else "") + \
        "".join("-" + kv.replace("=", "") for kv in EXTRA)
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{tag}.json"
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    res = json.loads(path.read_text()) if path.exists() else {
        "set": a.set, "variant": a.variant, "cut": a.cut if a.variant in ("cut", "both") else None,
        "profile": PROFILE, "speed": "max", "commit": commit, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "items": {}}
    for item in SETS[a.set]:
        if item in res["items"]:                       # resume after an interruption
            continue
        wav, rttm = files(item)
        t = time.monotonic()
        ev, info = gates.run_engine_on_file(settings(a.variant, a.cut), str(wav), str(raw / f"{tag}-{item}.jsonl"),
                                            0.0, None, None)
        words = shown_words(ev)
        t0 = M.audio_t0(ev)
        row = score(words, rttm, t0)
        row["offline"] = {f"{c:g}": score(at_cut(words, c), rttm, t0) for c in CUTS}
        if a.variant == "voice-sweep":           # cut-off x voice thresholds, from the one run
            row["grid"] = {f"{c:g}|{m:g}|{g:g}": score(at_cut(words, c, m, g), rttm, t0)
                           for c in [0.0] + CUTS for m in GRID_MIN for g in GRID_MARGIN}
        new = {w[2] for w in words if w[2] != M.UNKNOWN}
        row["labels_shown"] = len(new)
        row.update(errors=info.get("errors"), wall_s=round(time.monotonic() - t, 1),
                   peak_vram_mb=info.get("peak_vram_mb"))
        res["items"][item] = row
        res["totals"] = totals(res["items"])
        res["offline_totals"] = {f"{c:g}": totals({k: v["offline"][f"{c:g}"] for k, v in res["items"].items()})
                                 for c in CUTS}
        if a.variant == "voice-sweep":
            keys = next(iter(res["items"].values()))["grid"].keys()
            res["grid_totals"] = {k: totals({i: v["grid"][k] for i, v in res["items"].items()}) for k in keys}
        path.write_text(json.dumps(res, indent=1))
        print(f"{item}: wrong {row['wrong_pct']} % of {row['labelled']} labelled, unlabelled "
              f"{row['unlabelled_pct']} %  ({row['wall_s']} s)", flush=True)
    print(json.dumps({"totals": res["totals"], "offline_totals": res["offline_totals"]}, indent=1))


def summary() -> None:
    runs = {p.stem: json.loads(p.read_text()) for p in sorted(OUT.glob("*.json")) if p.stem != "summary"}
    lines = ["# Sure-labels gate — runs", "",
             "Wrong % = wrong labelled words ÷ labelled words; unlabelled % = unlabelled ÷ scored words "
             "(words with one reference speaker). Offline columns: the same run re-scored at a word "
             "cut-off from the recorded shares.", "",
             "| Run | Commit | Words | Wrong % | Unlabelled % | " + " | ".join(f"@{c:g} wrong / unl." for c in CUTS) + " |",
             "|---|---|---|---|---|" + "---|" * len(CUTS)]
    for name, r in runs.items():
        t, off = r.get("totals", {}), r.get("offline_totals", {})
        cells = [f"{off[f'{c:g}']['wrong_pct']} / {off[f'{c:g}']['unlabelled_pct']}" if f"{c:g}" in off else "-"
                 for c in CUTS]
        lines.append(f"| {name} | {r.get('commit')} | {t.get('scored')} | {t.get('wrong_pct')} | "
                     f"{t.get('unlabelled_pct')} | " + " | ".join(cells) + " |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    (OUT / "summary.json").write_text(json.dumps(
        {k: {kk: v for kk, v in r.items() if kk != "items"} | {"items": {i: {kk: vv for kk, vv in x.items()
                                                                              if kk not in ("offline", "grid")}
                                                                         for i, x in r.get("items", {}).items()}}
         for k, r in runs.items()}, indent=1))
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=sorted(SETS))
    ap.add_argument("--variant", default="baseline", choices=["baseline", "cut", "voice", "both", "voice-sweep"])
    ap.add_argument("--cut", type=float, default=0.8)
    ap.add_argument("--fusion", action="append", default=[], metavar="KEY=VALUE",
                    help="extra [fusion] setting, e.g. voice_doubt=on (repeatable)")
    ap.add_argument("--voice", type=float, nargs=2, metavar=("MIN", "MARGIN"), help="voice_min voice_margin")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    import logging
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    global VOICE
    EXTRA.extend(a.fusion)
    if a.voice:
        VOICE = tuple(a.voice)
    if a.summary:
        summary()
    else:
        run(a)


if __name__ == "__main__":
    main()
