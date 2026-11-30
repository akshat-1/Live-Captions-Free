"""Summarise per-meeting score files: python cluster/aggregate.py ~/scratch/lcf_runs"""
import glob
import json
import os
import sys

d = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/scratch/lcf_runs")
tot_ok = tot_n = 0
rows = []
for f in sorted(glob.glob(os.path.join(d, "*.score.json"))):
    s = json.load(open(f))
    a = s["attribution"]
    n = a["words_scored"]
    ok = round(a["accuracy"] * n) if n else 0
    tot_ok += ok
    tot_n += n
    rows.append((os.path.basename(f).split(".")[0], s["words"], n, a["accuracy"] * 100,
                 len(a["hyp_speakers"]), len(a["ref_speakers"]), a["words_in_overlap"],
                 100 * s.get("guessed_share", 0)))
print(f"{'meeting':9s} {'words':>6s} {'scored':>6s} {'acc%':>6s} {'hyp':>4s} {'ref':>4s} {'overlap':>7s} {'guess%':>6s}")
for r in rows:
    print(f"{r[0]:9s} {r[1]:6d} {r[2]:6d} {r[3]:6.1f} {r[4]:4d} {r[5]:4d} {r[6]:7d} {r[7]:6.1f}")
if tot_n:
    print(f"{'ALL':9s} {'':6s} {tot_n:6d} {100 * tot_ok / tot_n:6.1f}   (word-weighted)")
    print(f"mean of meetings: {sum(r[3] for r in rows) / len(rows):.1f}%   worst: {min(r[3] for r in rows):.1f}%")
