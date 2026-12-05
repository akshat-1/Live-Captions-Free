"""Milestone G2b: AMI accuracy and Gate 4a under a G2b variant (profile gpu-lite, max-speed replay).

  python scripts/ami_g2b.py --variant baseline --set-name subset --meetings IS1009a IS1009c ES2004b TS3003a
  python scripts/ami_g2b.py --variant all --set-name subset --meetings IS1009a IS1009c ES2004b TS3003a
  python scripts/ami_g2b.py --compare subset          # baseline vs all on the subset -> ami-subset.json
  python scripts/ami_g2b.py --variant all --set-name full --meetings ALL
  python scripts/ami_g2b.py --variant all --gate4a

Meetings are read from ~/.cache/lcf/ami/<meeting>.wav / .rttm. Scored like the cluster runs:
words with exactly one reference speaker, best one-to-one label mapping, word-weighted.
Clean (subset, decided before running): word-weighted accuracy >= baseline - 0.3 pt, every meeting
>= its baseline - 1.0 pt, guessed words <= 0.1 %.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gate_g2b import OFF, OUT, VARIANTS, merge, parse_set  # noqa: E402
from lcf.bench import gates, metrics as M  # noqa: E402
from lcf.config import load_settings  # noqa: E402

AMI = Path.home() / ".cache/lcf/ami"
ALL16 = ["EN2002a", "EN2002b", "EN2002c", "EN2002d", "ES2004a", "ES2004b", "ES2004c", "ES2004d",
         "IS1009a", "IS1009b", "IS1009c", "IS1009d", "TS3003a", "TS3003b", "TS3003c", "TS3003d"]


R2 = False          # --r2: round-2 variants (gate_g2b_r2.R2_VARIANTS), temporary empty voice store


def settings_for(variant: str, extra: list[str]):
    if R2:
        from gate_g2b_r2 import settings_r2
        return settings_r2(variant, extra, voices=None)
    over = merge(merge(OFF, VARIANTS[variant]), parse_set(extra))
    return load_settings(**merge(over, {"runtime": {"profile": "gpu-lite"}}))


def run_meetings(a) -> None:
    meetings = ALL16 if a.meetings == ["ALL"] else a.meetings
    s = settings_for(a.variant, a.set)
    tag = f"ami-{a.set_name}-{a.variant}"
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    res = {"variant": a.variant, "set": a.set, "profile": "gpu-lite", "speed": "max",
           "started": time.strftime("%Y-%m-%d %H:%M:%S"), "meetings": {}}
    path = OUT / f"{tag}.json"
    if path.exists():                                  # resume after an interruption
        res["meetings"] = json.loads(path.read_text()).get("meetings", {})
    for m in meetings:
        if m in res["meetings"]:
            continue
        t0 = time.monotonic()
        ev, info = gates.run_engine_on_file(s, str(AMI / f"{m}.wav"), str(raw / f"{tag}-{m}.jsonl"), 0.0, None, None)
        sc = gates.score_clip(ev, str(AMI / f"{m}.rttm"), None)
        at = sc["attribution"]
        g = info.get("g2b", {})
        res["meetings"][m] = {"words": sc["words"], "scored": at["words_scored"],
                              "accuracy": round(at["accuracy"] * 100, 2), "guessed": sc["guessed_words"],
                              "guess_pct": round(sc["guessed_share"] * 100, 3),
                              "hyp_speakers": len(at["hyp_speakers"]), "ref_speakers": len(at["ref_speakers"]),
                              "skipped_s": g.get("skipped_s", 0), "audio_s": g.get("audio_s"),
                              "skip_overlap_words": g.get("words_overlapping_diar_skip", 0),
                              "step_ms_p95": info.get("diar_step_ms_p95"), "errors": info.get("errors"),
                              "wall_s": round(time.monotonic() - t0, 1)}
        print(m, res["meetings"][m], flush=True)
        res.update(totals(res["meetings"]))
        path.write_text(json.dumps(res, indent=1))
    res.update(totals(res["meetings"]))
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "meetings"}, indent=1))


def totals(ms: dict) -> dict:
    n = sum(v["scored"] for v in ms.values())
    ok = sum(round(v["accuracy"] / 100 * v["scored"]) for v in ms.values())
    w = sum(v["words"] for v in ms.values())
    gs = sum(v["guessed"] for v in ms.values())
    return {"word_weighted_accuracy": round(100 * ok / max(n, 1), 2), "words_scored": n,
            "mean_accuracy": round(sum(v["accuracy"] for v in ms.values()) / max(len(ms), 1), 2),
            "guess_pct": round(100 * gs / max(w, 1), 3),
            "skip_overlap_words": sum(v.get("skip_overlap_words", 0) for v in ms.values())}


def compare(set_name: str, test: str = "all") -> None:
    b = json.loads((OUT / f"ami-{set_name}-baseline.json").read_text())
    a = json.loads((OUT / f"ami-{set_name}-{test}.json").read_text())
    rows, ok = [], True
    for m, bv in b["meetings"].items():
        av = a["meetings"].get(m)
        if av is None:
            continue
        d = round(av["accuracy"] - bv["accuracy"], 2)
        good = d >= -1.0
        ok &= good
        rows.append({"meeting": m, "baseline": bv["accuracy"], test: av["accuracy"], "delta": d,
                     "guess_pct_baseline": bv["guess_pct"], f"guess_pct_{test}": av["guess_pct"],
                     f"skipped_s_{test}": av["skipped_s"], "ok": good})
    dw = round(a["word_weighted_accuracy"] - b["word_weighted_accuracy"], 2)
    checks = {"word_weighted_delta_ge_-0.3": dw >= -0.3, "every_meeting_delta_ge_-1.0": ok,
              "guessed_le_0.1pct": a["guess_pct"] <= 0.1 and b["guess_pct"] <= 0.1,
              "skip_overlap_words_0": a.get("skip_overlap_words", 0) == 0}
    rep = {"set": set_name, "tested": test, "baseline": {k: v for k, v in b.items() if k != "meetings"},
           test: {k: v for k, v in a.items() if k != "meetings"}, "word_weighted_delta": dw,
           "meetings": rows, "checks": checks, "clean": all(checks.values())}
    (OUT / f"ami-{set_name}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def gate4a(a) -> None:
    from lcf.bench import speakers as SP
    s = settings_for(a.variant, a.set)
    raw = OUT / "raw" / f"gate4a-{a.variant}"
    raw.mkdir(parents=True, exist_ok=True)
    f = lambda m: (str(AMI / f"{m}.wav"), str(AMI / f"{m}.rttm"))  # noqa: E731
    rep = SP.run(s, f("ES2004a"), [f("ES2004b"), f("ES2004c")], [f("IS1009a"), f("IS1009b")], raw, 600.0, None)
    rows = SP.gate_rows(rep)
    rep["rows"] = [{"check": r[0], "measured": r[1], "ok": r[2]} for r in rows]
    rep["variant"] = a.variant
    (OUT / f"gate4a-{a.variant}.json").write_text(json.dumps(rep, indent=1, default=str))
    for r in rows:
        print(r)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="all", help=f"round 1: {sorted(VARIANTS)}; --r2: default, baseline, pin-nospin")
    ap.add_argument("--r2", action="store_true", help="round-2 variants (shipped default = 'default')")
    ap.add_argument("--set-name", default="subset")
    ap.add_argument("--meetings", nargs="+", default=["IS1009a", "IS1009c", "ES2004b", "TS3003a"])
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--compare", metavar="SET_NAME")
    ap.add_argument("--gate4a", action="store_true")
    a = ap.parse_args()
    global R2
    R2 = a.r2
    import logging
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if a.compare:
        compare(a.compare, a.variant)
    elif a.gate4a:
        gate4a(a)
    else:
        run_meetings(a)


if __name__ == "__main__":
    main()
