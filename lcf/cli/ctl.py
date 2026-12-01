"""lcf-ctl: control a running lcf-daemon (also meant for KDE global shortcuts).

  lcf-ctl list                       apps playing audio, microphones, attached feeds
  lcf-ctl attach --app firefox       switch the captions to an app (also --url, --file, --mic, --tab TITLE)
  lcf-ctl detach [STREAM|all]        pause / resume
  lcf-ctl overlay toggle|show|hide|lock|unlock
  lcf-ctl status | watch             watch prints committed caption lines
  lcf-ctl export [--format md|srt|vtt] [--session last] [-o FILE]
  lcf-ctl sessions
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys


@contextlib.contextmanager
def _connect(port: int):
    from websockets.sync.client import connect
    try:
        ws = connect(f"ws://127.0.0.1:{port}/events", open_timeout=3)
    except OSError:
        raise SystemExit(f"lcf-daemon is not running on port {port} (start it with: lcf-daemon)")
    with ws:
        json.loads(ws.recv())                   # hello
        yield ws


def call(port: int, req: dict, timeout: float = 15.0):
    with _connect(port) as ws:
        ws.send(json.dumps(dict(req, id=1)))
        while True:
            m = json.loads(ws.recv(timeout=timeout))
            if m.get("type") == "reply" and m.get("id") == 1:
                if not m["ok"]:
                    raise SystemExit(f"error: {m['error']}")
                return m["result"]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lcf-ctl", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    at = sub.add_parser("attach")
    g = at.add_mutually_exclusive_group(required=True)
    g.add_argument("--app"); g.add_argument("--url"); g.add_argument("--file"); g.add_argument("--tab")
    g.add_argument("--mic", nargs="?", const="default")
    at.add_argument("--browser", default="", help="with --tab: firefox / firedragon / ...")
    at.add_argument("--keep", action="store_true", help="keep the current feed (add instead of switch)")
    de = sub.add_parser("detach"); de.add_argument("stream_id", nargs="?", default="all")
    for c in ("pause", "resume"):
        sub.add_parser(c).add_argument("stream_id", nargs="?")
    ov = sub.add_parser("overlay"); ov.add_argument("action", choices=["toggle", "show", "hide", "lock", "unlock", "bigger", "smaller"])
    sub.add_parser("status")
    sub.add_parser("watch")
    ex = sub.add_parser("export")
    ex.add_argument("--format", default="md", choices=["md", "srt", "vtt"])
    ex.add_argument("--session", default="last")
    ex.add_argument("--feed", help="only this stream (times relative to when it was attached)")
    ex.add_argument("-o", "--output")
    sub.add_parser("sessions")
    a = p.parse_args(argv)

    from lcf.config import load_settings
    s = load_settings()
    port = a.port or s.server.port

    if a.cmd == "export":
        from lcf.export import export
        text = export(s.server.sessions_db, a.format, a.session, a.feed)
        if a.output:
            open(a.output, "w").write(text)
            print(f"wrote {a.output}")
        else:
            sys.stdout.write(text)
        return
    if a.cmd == "sessions":
        import time
        from lcf.export import list_sessions
        for r in list_sessions(s.server.sessions_db):
            t = time.strftime("%Y-%m-%d %H:%M", time.localtime(r["started_at"]))
            print(f"{r['id']}  {t}  {r['lines']:5d} lines  {r['feeds']}")
        return
    if a.cmd == "watch":
        cur = None                     # a line grows (same seg_id re-sent); print it when done
        try:
            with _connect(port) as ws:
                for raw in ws:
                    m = json.loads(raw)
                    if m.get("type") != "commit":
                        continue
                    if cur is not None and cur["seg_id"] != m["seg_id"]:
                        print(f"{cur['speaker']:>11}: {cur['text']}", flush=True)
                    cur = m
        except KeyboardInterrupt:
            pass
        return
    req: dict
    if a.cmd == "list":
        r = call(port, {"op": "list"})
        print("Feeds attached:")
        for f in r["feeds"] or [{"stream_id": "-", "label": "(none)", "state": ""}]:
            print(f"  {f['stream_id']:10s} {f['label']}  {f['state']}")
        print("Apps playing audio (lcf-ctl attach --app SERIAL|NAME):")
        for x in r["apps"]:
            print(f"  serial {x['serial']:<6} pid {str(x['pid']):7s} {x['state']:8s} {x['label']}")
        print("Microphones (lcf-ctl attach --mic NAME):")
        for x in r["mics"]:
            print(f"  {'*' if x['default'] else ' '} {x['name']}")
        return
    if a.cmd == "attach":
        if a.app:
            req = {"kind": "app", "target": a.app}
        elif a.url:
            req = {"kind": "url", "url": a.url}
        elif a.file:
            import os
            req = {"kind": "file", "path": os.path.abspath(a.file)}
        elif a.tab:
            req = {"kind": "tab", "title": a.tab, "browser": a.browser}
        else:
            req = {"kind": "mic", "name": a.mic}
        req.update(op="attach", replace=not a.keep)
    elif a.cmd == "detach":
        req = {"op": "detach", "stream_id": a.stream_id}
    elif a.cmd in ("pause", "resume"):
        req = {"op": a.cmd, "stream_id": a.stream_id}
    elif a.cmd == "overlay":
        req = {"op": "ui", "action": a.action}
    else:
        req = {"op": "status"}
    print(json.dumps(call(port, req), indent=2))


if __name__ == "__main__":
    main()
