"""lcf-ctl: control a running lcf-daemon (also meant for KDE global shortcuts).

  lcf-ctl list                       apps playing audio, microphones, attached feeds
  lcf-ctl attach --app firefox       switch the captions to an app (also --url, --file, --mic, --tab TITLE)
  lcf-ctl detach [STREAM|all]        pause / resume
  lcf-ctl overlay toggle|show|hide|lock|unlock
  lcf-ctl status | watch             watch prints committed caption lines
  lcf-ctl export [--format md|srt|vtt] [--session last] [-o FILE]
  lcf-ctl sessions
  lcf-ctl vocab list|add|remove|clear [WORDS...]   custom words (names, products, jargon)
  lcf-ctl voices [forget NAME]       saved speaker voices
  lcf-ctl lang [CODE]                caption language (list / switch; downloads once if needed)
  lcf-ctl install-shortcuts          KDE global shortcuts: Meta+Ctrl+C show/hide captions,
                                     Meta+Ctrl+P pause/resume, Meta+Ctrl+U unlock to move the bar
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
    ov = sub.add_parser("overlay"); ov.add_argument("action", choices=["toggle", "show", "hide", "lock", "unlock", "bigger", "smaller", "menu", "transcript"])
    sub.add_parser("status")
    sub.add_parser("watch")
    ex = sub.add_parser("export")
    ex.add_argument("--format", default="md", choices=["md", "srt", "vtt"])
    ex.add_argument("--session", default="last")
    ex.add_argument("--feed", help="only this stream (times relative to when it was attached)")
    ex.add_argument("-o", "--output")
    sub.add_parser("sessions")
    vo = sub.add_parser("vocab", help="custom words: names, products, jargon")
    vo.add_argument("action", choices=["list", "add", "remove", "clear"])
    vo.add_argument("words", nargs="*", help='e.g. Akshat "Grafana Cloud" Kubernetes')
    lg = sub.add_parser("lang", help="caption language: list, or switch (downloads it if needed)")
    lg.add_argument("code", nargs="?")
    vs = sub.add_parser("voices", help="saved speaker voices")
    vs.add_argument("action", nargs="?", choices=["list", "forget"], default="list")
    vs.add_argument("name", nargs="?")
    sh = sub.add_parser("install-shortcuts")
    sh.add_argument("--remove", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "install-shortcuts":
        return install_shortcuts(a.remove)

    from lcf.config import load_settings
    s = load_settings()
    from lcf.server import discover
    port = discover.client_port(a.port, s.server.port)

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
    if a.cmd == "vocab":
        op = {"list": "vocabulary", "add": "add_words", "remove": "remove_words", "clear": "set_vocabulary"}[a.action]
        r = call(port, {"op": op, "words": a.words, "terms": []})
        print("\n".join(r["terms"]) if r["terms"] else "(no custom words)")
        if r.get("note"):
            print("note:", r["note"])
        return
    if a.cmd == "lang":
        if a.code:
            r = call(port, {"op": "set_language", "code": a.code})
            print(f"{r['language']}: " + {"ready": "in use",
                                           "loading": "loading, switches in a few seconds"}.get(
                r["status"], f"downloading ({r.get('size_mb')} MB), switches when done"))
            return
        for x in call(port, {"op": "languages"}):
            mark = "*" if x["current"] else " "
            state = "installed" if x["installed"] else f"{x['size_mb']} MB download"
            print(f"{mark} {x['code']:4s} {x['name']:18s} {state}")
        return
    if a.cmd == "voices":
        voices = call(port, {"op": "voices"})
        if a.action == "forget":
            hit = [v for v in voices if v["name"].lower() == (a.name or "").lower()]
            if not hit:
                raise SystemExit(f"no saved voice named {a.name!r}")
            call(port, {"op": "forget_voice", "profile_id": hit[0]["profile_id"]})
            print(f"forgot {hit[0]['name']}")
            return
        for v in voices:
            print(f"{v['name']:24s} {'voice saved' if v['voice_known'] else 'not heard yet'} ({v['updates']} updates)")
        if not voices:
            print("(no saved voices: click a speaker label on the caption bar to name someone)")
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
        if a.cmd == "pause" and a.stream_id == "toggle":       # one key for both
            feeds = call(port, {"op": "status"})["feeds"]
            paused = any(f["state"] == "paused" for f in feeds)
            req = {"op": "resume" if paused else "pause"}
    elif a.cmd == "overlay":
        req = {"op": "ui", "action": a.action}
    else:
        req = {"op": "status"}
    print(json.dumps(call(port, req), indent=2))


SHORTCUTS = [   # (file id, name, lcf-ctl args, default key) - keys checked free on KDE Plasma 6
    ("lcf-captions-toggle", "Live captions: show / hide", "overlay toggle", "Meta+Ctrl+C"),
    ("lcf-captions-pause", "Live captions: pause / resume", "pause toggle", "Meta+Ctrl+P"),
    ("lcf-captions-unlock", "Live captions: unlock bar to move", "overlay unlock", "Meta+Ctrl+U"),
    ("lcf-captions-transcript", "Live captions: transcript panel", "overlay transcript", "Meta+Ctrl+T"),
]


def install_shortcuts(remove: bool = False) -> None:
    """KDE picks up global shortcuts from .desktop files carrying X-KDE-Shortcuts (like Konsole's
    Ctrl+Alt+T). On Wayland an app cannot grab keys itself, so this is the supported route;
    keys can be changed later in System Settings -> Keyboard -> Shortcuts."""
    import os
    import shutil
    import subprocess
    from pathlib import Path
    if sys.platform != "linux":
        print("System-wide shortcuts on Windows are registered by the overlay itself while it runs:\n"
              "  Ctrl+Alt+C show/hide captions   Ctrl+Alt+P pause/resume   Ctrl+Alt+U lock/unlock\n"
              "  Ctrl+Alt+T transcript\n"
              "On macOS use the menu-bar icon (or bind `lcf-ctl overlay toggle` etc. in Shortcuts.app).")
        return
    apps = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "applications"
    exe = shutil.which("lcf-ctl") or str(Path(sys.executable).with_name("lcf-ctl"))
    for fid, name, args, key in SHORTCUTS:
        f = apps / f"{fid}.desktop"
        if remove:
            f.unlink(missing_ok=True)
            continue
        apps.mkdir(parents=True, exist_ok=True)
        f.write_text("[Desktop Entry]\nType=Application\n"
                     f"Name={name}\nExec={exe} {args}\nIcon=media-view-subtitles-symbolic\n"
                     "NoDisplay=true\nTerminal=false\nX-KDE-GlobalAccel-CommandShortcut=true\n"
                     f"X-KDE-Shortcuts={key}\n")
        print(("removed " if remove else f"{key:12s} ") + name)
    for tool in ("kbuildsycoca6", "kbuildsycoca5"):
        if shutil.which(tool):
            subprocess.run([tool], capture_output=True)
            break
    if not remove:
        print("If a key does not work, set it in System Settings -> Keyboard -> Shortcuts "
              "(search 'Live captions').")


if __name__ == "__main__":
    main()
