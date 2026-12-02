"""lcf-bench: run the milestone gates and print pass/fail tables.

  lcf-bench ingest --minutes 10 --file testdata/ES2004a.Mix-Headset.wav      # Gate 1 (replay)
  lcf-bench ingest --minutes 10 --app firefox                                 # Gate 1 (live app)
  lcf-bench ingest --minutes 2 --isolation                                    # Gate 1 isolation test
  lcf-bench asr-diar --clip testdata/ES2004a.Mix-Headset.wav --rttm testdata/ES2004a.rttm \
                     --start 240 --duration 300 --silence testdata/silence_music.wav  # Gate 2
  lcf-bench score --log logs/x.jsonl --rttm testdata/ES2004a.rttm             # re-score a log
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table

from lcf.cli.common import setup_logging

CHIME = "/usr/share/sounds/freedesktop/stereo/message-new-instant.oga"


def table(title: str, rows: list[tuple[str, str, bool | None]]) -> bool:
    t = Table(title=title, show_lines=False)
    t.add_column("check")
    t.add_column("measured")
    t.add_column("result")
    ok = True
    for name, val, passed in rows:
        if passed is None:                       # informational row
            t.add_row(name, val, "[blue]INFO[/]")
            continue
        ok &= passed
        t.add_row(name, val, "[green]PASS[/]" if passed else "[red]FAIL[/]")
    Console().print(t)
    return ok


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lcf-bench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    g1 = sub.add_parser("ingest", help="Gate 1: capture reliability")
    g1.add_argument("--minutes", type=float, default=10)
    g1.add_argument("--file")
    g1.add_argument("--app")
    g1.add_argument("--mic", action="store_true")
    g1.add_argument("--isolation", action="store_true",
                    help="also run the app-isolation test on a temporary silent null sink")
    g1.add_argument("--isolation-minutes", type=float, default=1.0)

    g2 = sub.add_parser("asr-diar", help="Gate 2: latency + accuracy on a replayed clip")
    g2.add_argument("--clip", required=True)
    g2.add_argument("--rttm", required=True)
    g2.add_argument("--start", type=float)
    g2.add_argument("--duration", type=float)
    g2.add_argument("--speed", type=float, default=1.0)
    g2.add_argument("--silence", help="silence/music clip that must produce zero words")
    g2.add_argument("--asr-device", choices=["cuda", "cpu"])
    g2.add_argument("--diar-device", choices=["cuda", "cpu"])
    g2.add_argument("--show", action="store_true", help="print caption lines while running")

    sc = sub.add_parser("score", help="score an existing session log")
    sc.add_argument("--log", required=True)
    sc.add_argument("--rttm", required=True)
    sc.add_argument("--start", type=float)

    lv = sub.add_parser("live", help="Gate 3: record a live session on a running lcf-daemon")
    lv.add_argument("--minutes", type=float, default=20.0)
    lv.add_argument("--port", type=int)
    lv.add_argument("--switch", action="append", default=[], metavar="KIND:TARGET",
                    help="hot-switch to these feeds in turn, e.g. app:firedragon file:clip.wav "
                         "url:rtsp://... tab:'Title' (repeatable)")
    lv.add_argument("--switch-every", type=float, default=60.0, help="seconds between switches")

    spk = sub.add_parser("speakers", help="Gate 4a: name speakers, restart, recognise them in another meeting")
    spk.add_argument("--enroll", nargs=2, required=True, metavar=("WAV", "RTTM"))
    spk.add_argument("--test", nargs=2, action="append", default=[], metavar=("WAV", "RTTM"))
    spk.add_argument("--strangers", nargs=2, action="append", default=[], metavar=("WAV", "RTTM"))
    spk.add_argument("--duration", type=float, help="only the first N seconds of each test meeting")
    spk.add_argument("--enroll-duration", type=float, help="only the first N seconds of the enrolment meeting")

    for sp in (g1, g2, sc, lv, spk):
        sp.add_argument("--config", help="TOML overriding config/default.toml")
        sp.add_argument("--out", default="reports")
        sp.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    setup_logging(a.verbose, quiet_console=True)

    from lcf.config import load_settings
    from lcf.bench import gates, metrics as M

    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.cmd == "ingest":
        from lcf.sources.pipewire_app import MicSource, PipeWireAppSource
        from lcf.sources.replay import FileReplaySource
        s = load_settings(a.config)
        srcs = []
        if a.file:
            srcs.append(FileReplaySource(a.file, speed=1.0))
        if a.app:
            srcs.append(PipeWireAppSource(a.app))
        if a.mic:
            srcs.append(MicSource())
        res: dict = {"streams": {}}
        if srcs:
            res = gates.run_ingest(srcs, a.minutes * 60, s)
            res.pop("_audio", None)
        iso = None
        if a.isolation:
            speech = a.file or str(Path("testdata/ES2004a.Mix-Headset.wav"))
            iso = gates.isolation_test(s, a.isolation_minutes * 60, speech, CHIME)
            if not srcs:
                res = {"streams": {}, "rss_mb_start": None, "rss_mb_end": None, "rss_growth_mb": 0.0}
        report = {"gate": 1, "ingest": res, "isolation": iso}
        M.dump(report, out / f"gate1-{stamp}.json")
        ok = table("Gate 1 — getting audio in reliably", gates.gate1_verdict(res, iso, a.minutes * 60)
                   if srcs else gates.gate1_verdict({"streams": {}, "rss_mb_start": None,
                                                     "rss_mb_end": None, "rss_growth_mb": 0.0}, iso, 0))
        print(f"report: {out / f'gate1-{stamp}.json'}")
        raise SystemExit(0 if ok else 1)

    if a.cmd == "asr-diar":
        over: dict = {}
        if a.asr_device:
            over["asr"] = {"provider": a.asr_device}
        if a.diar_device:
            over["diar"] = {"provider": a.diar_device}
        s = load_settings(a.config, **over)
        log = out / f"gate2-{stamp}-clip.jsonl"
        ev, info = gates.run_engine_on_file(s, a.clip, str(log), a.speed, a.start, a.duration, a.show)
        clip = gates.score_clip(ev, a.rttm, a.start)
        sil_words = None
        if a.silence:
            slog = out / f"gate2-{stamp}-silence.jsonl"
            sev, sinfo = gates.run_engine_on_file(s, a.silence, str(slog), 0.0, None, None)
            sil = M.final_words(sev)
            sil_words = len(sil)
            info["silence_words"] = [w.w for w in sil][:50]
        report = {"gate": 2, "clip": clip, "run": info, "silence_words": sil_words,
                  "settings": json.loads(s.model_dump_json())}
        M.dump(report, out / f"gate2-{stamp}.json")
        ok = table("Gate 2 — captions with speakers", gates.gate2_verdict(clip, sil_words, info))
        print(f"report: {out / f'gate2-{stamp}.json'}  log: {log}")
        raise SystemExit(0 if ok else 1)

    if a.cmd == "live":
        from lcf.bench import live
        s = load_settings(a.config)
        sw = []
        for spec in a.switch:
            kind, _, target = spec.partition(":")
            key = {"app": "target", "file": "path", "url": "url", "tab": "title"}.get(kind)
            if key is None:
                raise SystemExit(f"bad --switch {spec!r}: use app:, file:, url: or tab:")
            if kind == "file":
                target = str(Path(target).resolve())
            sw.append({"kind": kind, key: target})
        print(f"recording {a.minutes:g} min from lcf-daemon"
              + (f", switching feeds {len(sw)} times" if sw else "") + " ... (Ctrl+C stops early)")
        def tick(L):
            print(f"  {(time.monotonic() - L.t0) / 60:5.1f} min  vram {L.vram[-1] if L.vram else 0:.0f} MB  "
                  f"lag {L.lag[-1] if L.lag else 0:.0f} ms  lines {len(L.commits)}", flush=True)
        try:
            log = live.run(a.port or s.server.port, a.minutes, sw, a.switch_every, on_tick=tick)
        except KeyboardInterrupt:
            raise SystemExit("stopped")
        rows = live.gate3_rows(log, s.runtime.vram_limit_mb, a.minutes)
        ok = table("Gate 3 — live feeds", rows)
        rep = out / f"gate3-{stamp}.json"
        M.dump({"rows": rows, "switches": log.switches, "feeds": log.feeds_seen,
                "vram": log.vram, "rss": log.rss, "lag": log.lag}, rep)
        print(f"report: {rep}")
        raise SystemExit(0 if ok else 1)

    if a.cmd == "speakers":
        from lcf.bench import speakers as SP
        s = load_settings(a.config)
        rep = SP.run(s, tuple(a.enroll), [tuple(x) for x in a.test], [tuple(x) for x in a.strangers], out,
                     a.duration, a.enroll_duration)
        ok = table("Gate 4a — naming and recognising speakers", SP.gate_rows(rep))
        path = out / f"gate4a-{stamp}.json"
        M.dump(rep, path)
        print(f"report: {path}")
        raise SystemExit(0 if ok else 1)

    if a.cmd == "score":
        ev = M.load_events(a.log)
        clip = gates.score_clip(ev, a.rttm, a.start)
        print(json.dumps(clip, indent=2, default=str))


if __name__ == "__main__":
    main()
