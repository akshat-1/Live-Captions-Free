"""lcf-daemon: run the captioning engine as a local service (models stay loaded; feeds are attached
and switched by the overlay, the browser extension or lcf-ctl).

  lcf-daemon                      # then: lcf-overlay, or the browser extension
  lcf-daemon --app firefox        # attach a feed right away
"""
from __future__ import annotations

import argparse
import asyncio
import signal

from lcf.cli.common import setup_logging


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lcf-daemon", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="TOML file overriding config/default.toml")
    p.add_argument("--port", type=int)
    p.add_argument("--cpu", action="store_true", help="run the models on the CPU (= --profile cpu)")
    p.add_argument("--profile", choices=["auto", "gpu", "gpu-lite", "cpu"],
                   help="which model runs where (default: auto, from the free GPU memory)")
    p.add_argument("--no-diar", action="store_true")
    p.add_argument("--no-save", action="store_true", help="do not save the session to SQLite")
    p.add_argument("--app", help="attach this application at start")
    p.add_argument("--url", help="attach this stream URL at start")
    p.add_argument("--file", help="replay this file (real time) at start")
    p.add_argument("--mic", nargs="?", const="default", default=None, help="also caption the microphone as 'You'")
    p.add_argument("--lang", help="caption language (default: the last one chosen, else English)")
    p.add_argument("--unload-languages", action="store_true",
                   help="free a language's model when switching away (less memory, slower switch back)")
    p.add_argument("--log", help="also write every event to this JSONL file")
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    setup_logging(a.verbose)

    from lcf.config import load_settings
    from lcf.server.daemon import Daemon
    over: dict = {}
    if a.cpu:
        over = {"asr": {"provider": "cpu"}, "diar": {"provider": "cpu"}, "runtime": {"profile": "cpu"}}
    if a.profile:
        over.setdefault("runtime", {})["profile"] = a.profile
    if a.no_diar:
        over.setdefault("diar", {})["enabled"] = False
    if a.port:
        over["server"] = {"port": a.port}
    if a.unload_languages:
        over.setdefault("runtime", {})["keep_language_models"] = False
    from lcf.asr import languages as L
    lang = a.lang or L.remembered()
    if lang:
        over.setdefault("runtime", {})["language"] = lang
    s = load_settings(a.config, **over)
    if s.runtime.language not in s.models.get("asr", {}) or not L.installed(s, s.runtime.language):
        print(f"note: language {s.runtime.language!r} is not installed; using English "
              f"(install with: lcf-models fetch --lang {s.runtime.language})")
        s.runtime.language = "en"
    extra = []
    if a.log:
        from lcf.sinks.jsonl import JsonlSink
        extra.append(JsonlSink(a.log, s.output.log_dir))
    from lcf.server import discover
    host, want = s.server.host, s.server.port
    if not discover.port_free(host, want):
        if discover.is_lcf_daemon(host, want):
            raise SystemExit(f"lcf-daemon is already running on port {want}. Use it (lcf-overlay, "
                             f"lcf-ctl) or stop it first.")
        if a.port:
            raise SystemExit(f"port {want} is used by another program; pick another --port")
        free = next((p for p in discover.PORT_RANGE if discover.port_free(host, p)), None)
        if free is None:
            raise SystemExit(f"ports {discover.PORT_RANGE.start}-{discover.PORT_RANGE.stop - 1} are all busy; "
                             "use --port")
        print(f"note: port {want} is used by another program; using {free} instead "
              "(the overlay, lcf-ctl and the browser extension find it automatically)")
        s.server.port = free
    d = Daemon(s, extra_sinks=extra, save_sessions=not a.no_save)
    for n in d.engine.notices:
        print(f"note: {n}", flush=True)
    for kind, val in (("app", a.app), ("url", a.url), ("file", a.file)):
        if val:
            req = {"kind": kind, "target": val, "url": val, "path": val}
            print("attached:", d.attach(req))
    if a.mic:
        print("attached:", d.attach({"kind": "mic", "name": a.mic}))
    print(f"lcf-daemon ready on ws://{s.server.host}:{s.server.port}  (session "
          f"{d.sqlite.session_id if d.sqlite else 'not saved'}; Ctrl+C to stop)", flush=True)

    loop = asyncio.new_event_loop()
    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, d.stop)
    except NotImplementedError:              # Windows: no loop signal handlers; Ctrl+C raises instead
        pass
    discover.write(s.server.port)
    try:
        loop.run_until_complete(d.serve())
    except KeyboardInterrupt:
        d.stop()
    finally:
        discover.clear()


if __name__ == "__main__":
    main()
