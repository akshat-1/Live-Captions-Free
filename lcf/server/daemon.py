"""lcf-daemon: keeps the models loaded and serves captions on ws://127.0.0.1:8765.

Endpoints
  /events   every client (overlay, browser extension, lcf-ctl) receives caption events (JSON, one
            per message) and may send control commands: {"op": ..., "id": n, ...} -> a reply
            {"type": "reply", "id": n, "ok": bool, "result" | "error"}.
  /ingest   the Chrome extension streams a tab's audio: first a JSON text message
            {"label": "...", "url": "...", "sample_rate": 16000}, then binary float32 mono frames.

Control ops
  list                        apps playing audio, microphones, attached feeds
  attach  kind=app|tab|url|file|mic  (+ target / title / browser / path / url / speed / name)
          replace=true        detach other non-mic feeds first (the usual "switch feed")
  detach  stream_id|"all"     pause / resume [stream_id]
  ui      action=toggle|show|hide|lock|unlock|...  (forwarded to overlays)
  status                      engine + feeds summary

Safety: binds 127.0.0.1 only; rejects any browser Origin that is not one of our extensions (so a
web page cannot read captions or inject audio) and Host headers other than localhost (DNS
rebinding). Every client has a bounded send queue (tentative/status events are dropped first).
"""
from __future__ import annotations

import asyncio
import fnmatch
import http
import json
import logging
import threading
from collections import deque
from urllib.parse import urlparse

import numpy as np

from lcf.config import Settings
from lcf.events import FeedInfo, Feeds, to_json

log = logging.getLogger(__name__)

DROPPABLE = ("tentative", "status", "activity")


class _Client:
    def __init__(self, ws, cap: int) -> None:
        self.ws, self.cap = ws, cap
        self.q: deque[tuple[str, str]] = deque()
        self.wake = asyncio.Event()
        self.dropped = 0

    def push(self, kind: str, msg: str) -> None:
        if len(self.q) >= self.cap:
            # drop the oldest droppable event; if none, the oldest of all
            for i, (k, _) in enumerate(self.q):
                if k in DROPPABLE:
                    del self.q[i]
                    break
            else:
                self.q.popleft()
            self.dropped += 1
        self.q.append((kind, msg))
        self.wake.set()

    async def pump(self) -> None:
        while True:
            await self.wake.wait()
            self.wake.clear()
            while self.q:
                _, msg = self.q.popleft()
                await self.ws.send(msg)


class Hub:
    """CaptionEventSink that fans events out to WebSocket clients (called from the engine thread)."""

    def __init__(self, cap: int) -> None:
        self.cap = cap
        self.clients: set[_Client] = set()
        self.loop: asyncio.AbstractEventLoop | None = None
        self.last_feeds: str | None = None

    def emit(self, ev) -> None:
        msg = to_json(ev)
        if ev.type == "feeds":
            self.last_feeds = msg
        self.send(ev.type, msg)

    def send(self, kind: str, msg: str) -> None:
        if self.loop is None:
            return
        self.loop.call_soon_threadsafe(self._fanout, kind, msg)

    def _fanout(self, kind: str, msg: str) -> None:
        for c in list(self.clients):
            c.push(kind, msg)

    def close(self) -> None:
        pass


def origin_allowed(origin: str | None, patterns: list[str]) -> bool:
    if not origin:                       # local programs (overlay, lcf-ctl) send no Origin
        return True
    return any(fnmatch.fnmatch(origin, p) for p in patterns)


def host_allowed(host: str | None) -> bool:
    if not host:
        return True
    h = host.rsplit(":", 1)[0].strip("[]").lower()
    return h in ("127.0.0.1", "localhost", "::1")


class Daemon:
    def __init__(self, settings: Settings, engine=None, extra_sinks: list | None = None,
                 save_sessions: bool = True, title: str | None = None) -> None:
        from lcf.engine import Engine
        self.s = settings
        self.hub = Hub(settings.server.client_queue)
        sinks = [self.hub] + list(extra_sinks or [])
        self.engine = engine or Engine(settings, [], sinks, persistent=True)
        self.engine.on_language = self._language_loaded
        self.engine.on_notice = self.notice          # e.g. "speaker labels are falling behind"
        if engine is not None:
            self.engine.sinks[:0] = [self.hub]
        self.sqlite = None
        if save_sessions:
            from lcf.sinks.sqlite import SqliteSink
            self.sqlite = SqliteSink(settings.server.sessions_db, self.engine.clock.seconds, title)
            self.engine.sinks.append(self.sqlite)
        self._feeds_sig = None
        self._server = None
        self._engine_thread: threading.Thread | None = None
        self.loop: asyncio.AbstractEventLoop | None = None

    # ---- feeds --------------------------------------------------------------------------------
    def publish_feeds(self, force: bool = False) -> None:
        feeds = self.engine.feeds()
        sig = json.dumps(feeds, sort_keys=True)
        if sig == self._feeds_sig and not force:
            return
        self._feeds_sig = sig
        ev = Feeds(feeds=[FeedInfo(stream_id=f["stream_id"], label=f["label"], local=f["local"],
                                   state="detaching" if f["detaching"] else f["state"],
                                   pid=f.get("pid"), app=f.get("app") or "", mic=f.get("mic"),
                                   serial=f.get("serial"))
                          for f in feeds],
                   session_id=self.sqlite.session_id if self.sqlite else None)
        ev.t_emit = round(self.engine.clock.seconds(), 4)
        self.engine._to_sinks(ev)

    def build_source(self, req: dict):
        from lcf.sources import capture
        from lcf.sources.ffmpeg_stream import FFmpegStreamSource
        from lcf.sources.replay import FileReplaySource
        kind = req.get("kind")
        if kind == "app":
            node = capture.find_app(str(req["target"]))
            if node is None:
                raise LookupError(f"no application matching {req['target']!r} is playing audio")
            return capture.app_source(node, stream_id="app")
        if kind == "tab":          # Firefox family: the tab's own stream (Linux) / its browser
            title, browser = str(req.get("title", "")), str(req.get("browser", ""))
            node, cands = capture.find_tab(title, browser)
            if node is None:
                names = "; ".join(f"{n.serial}: {n.label} ({n.state})" for n in cands[:6]) or "none"
                raise LookupError(f"could not tell which audio stream is this tab; pick one: {names}")
            return capture.app_source(node, stream_id="tab", tab_title=title, browser=browser)
        if kind == "url":
            return FFmpegStreamSource(str(req["url"]))
        if kind == "file":
            return FileReplaySource(str(req["path"]), speed=float(req.get("speed", 1.0)),
                                    start_s=req.get("start"), duration_s=req.get("duration"))
        if kind == "mic":
            return capture.mic_source(req.get("name"))
        raise ValueError(f"unknown feed kind {kind!r} (app, tab, url, file, mic)")

    def attach(self, req: dict) -> dict:
        src = self.build_source(req)
        replaced = []
        if req.get("replace", True) and src.channel != "local":
            for f in self.engine.feeds():
                if not f["local"] and not f["detaching"]:
                    self.engine.detach(f["stream_id"])
                    replaced.append(f["stream_id"])
        sid = self.engine.attach(src)
        self.publish_feeds()
        return {"stream_id": sid, "label": src.label, "replaced": replaced}

    def list_sources(self) -> dict:
        from lcf.sources import capture
        try:
            apps = capture.list_apps()
        except Exception as e:
            apps = []
            log.warning("listing apps (%s) failed: %s", capture.backend(), e)
        try:
            mics, default_mic = capture.list_mics()
        except Exception as e:
            mics, default_mic = [], None
            log.warning("listing microphones failed: %s", e)
        return {"apps": [{"serial": n.serial, "pid": n.pid, "label": n.label, "state": n.state,
                          "app": n.app_name or n.binary, "title": n.media_name} for n in apps],
                "mics": [{"name": n.node_name, "label": n.description or n.label,
                          "default": n.node_name == default_mic} for n in mics],
                "feeds": self.engine.feeds()}

    def status(self) -> dict:
        m = self.engine.monitor
        return {"feeds": self.engine.feeds(), "vram_mb": m.vram_mb, "rss_mb": round(m.rss_mb, 1),
                "notices": self.engine.notices, "errors": self.engine.errors,
                "session_id": self.sqlite.session_id if self.sqlite else None,
                "clients": len(self.hub.clients)}

    def handle_op(self, req: dict) -> dict | list | bool:
        op = req.get("op")
        if op == "list":
            return self.list_sources()
        if op == "attach":
            return self.attach(req)
        if op == "detach":
            target = req.get("stream_id", "all")
            ids = [f["stream_id"] for f in self.engine.feeds()] if target == "all" else [target]
            done = [i for i in ids if self.engine.detach(i)]
            self.publish_feeds()
            return {"detached": done}
        if op in ("pause", "resume"):
            r = self.engine.set_paused(op == "pause", req.get("stream_id"))
            self.publish_feeds()
            return {"streams": r}
        if op == "ui":
            self.hub.send("ui", json.dumps({"type": "ui", "action": req.get("action", "toggle"),
                                            "arg": req.get("arg")}))
            return True
        if op == "set_diar_device":    # {"device": "gpu"}: speaker labels to the GPU (this session)
            return self.engine.set_diar_device(str(req.get("device", "gpu")))
        if op == "status":
            return self.status()
        if op == "name_speaker":       # {"speaker": "SPEAKER_02", "name": "Alex", "stream_id"?: ...}
            sid = req.get("stream_id") or next((f["stream_id"] for f in reversed(self.engine.feeds())
                                                if not f["local"]), None)
            if sid is None:
                raise ValueError("no feed attached")
            return self.engine.name_speaker(sid, str(req["speaker"]), str(req.get("name", "")))
        if op == "languages":
            from lcf.asr import languages as L
            return L.listing(self.engine.s)
        if op == "set_language":       # installed: switch now; otherwise download, then switch
            from lcf.asr import languages as L
            code = str(req["code"])
            if code not in self.engine.s.models.get("asr", {}):
                raise ValueError(f"unknown language {code!r}")
            if L.installed(self.engine.s, code):
                status = self.engine.set_language(code)       # "ready" or "loading" (background)
                L.remember(code)
                if status == "loading":
                    self.notice(f"Loading {self._lang_name(code)}… captions switch in a few seconds.")
                return {"language": code, "status": status}
            threading.Thread(target=self._install_language, args=(code,), daemon=True).start()
            e = self.engine.s.models["asr"][code]
            return {"language": code, "status": "installing", "size_mb": e.get("size_mb")}
        if op in ("vocabulary", "set_vocabulary", "add_words", "remove_words"):
            eng = self.engine
            terms = list(eng.vocabulary)
            if op == "set_vocabulary":
                terms = list(req.get("terms") or [])
            elif op == "add_words":
                terms += list(req.get("words") or [])
            elif op == "remove_words":
                drop = {w.strip().lower() for w in req.get("words") or []}
                terms = [t for t in terms if t.lower() not in drop]
            if op != "vocabulary":
                terms = eng.set_vocabulary(terms)
            return {"terms": terms, "active": eng.vocabulary_active,
                    "note": None if eng.vocabulary_active else
                    "custom words need [asr] decoding = \"auto\" or \"modified_beam_search\" (restart lcf-daemon)"}
        if op in ("voices", "forget_voice", "rename_voice"):
            spk = self.engine.speakers
            if spk is None:
                raise ValueError("speaker naming is off (run `lcf-models fetch` for the voice model)")
            if op == "forget_voice":
                return {"forgotten": spk.store.forget(str(req["profile_id"]))}
            if op == "rename_voice":
                spk.store.rename(str(req["profile_id"]), str(req["name"]))
            return [{"profile_id": p.profile_id, "name": p.name, "voice_known": p.centroid is not None,
                     "updates": p.n_updates} for p in sorted(spk.store.all(), key=lambda p: p.name.lower())]
        if op == "transcript":         # this session's lines so far (for the transcript panel)
            if self.sqlite is None:
                return []
            self.sqlite.sync()
            from lcf.sinks.sqlite import connect
            db = connect(self.s.server.sessions_db)
            sid = self.sqlite.session_id
            from lcf.sinks.sqlite import name_history
            names = {(st, lab): n for st, lab, n in db.execute(
                "SELECT stream_id, label, name FROM speaker_names WHERE session_id = ?", (sid,))}
            hist = name_history(db, sid)                # names by line start, if they have times
            rows = db.execute("SELECT seg_id, stream_id, speaker, t0, t1, text FROM segments WHERE session_id = ? "
                              "ORDER BY t0 DESC LIMIT ?", (sid, int(req.get("limit", 2000)))).fetchall()
            db.close()

            def name(b, c, d):
                return names.get((b, c)) if hist is None else hist.name(b, c, d)
            return [{"seg_id": a, "stream_id": b, "speaker": c, "name": name(b, c, d), "t0": d, "t1": e,
                     "text": f} for a, b, c, d, e, f in reversed(rows)]
        if op == "export":            # {"format": "md|srt|vtt", "session": "current|last|<id>"}
            from lcf.export import export
            sess = req.get("session", "current")
            if sess == "current":
                if self.sqlite is None:
                    raise ValueError("this daemon is not saving sessions (--no-save)")
                self.sqlite.sync()
                sess = self.sqlite.session_id
            return {"text": export(self.s.server.sessions_db, req.get("format", "md"), sess,
                                   req.get("stream_id")), "session_id": sess}
        raise ValueError(f"unknown op {op!r}")

    def notice(self, text: str, action: dict | None = None) -> None:
        """A short message for the user (the overlay shows it as a notification). `action`: an op
        the user can run from the notification with one click, {"op": ..., "label": ..., ...}."""
        m: dict = {"type": "notice", "text": text}
        if action:
            m["action"] = action
        self.hub.send("notice", json.dumps(m))

    def _lang_name(self, code: str) -> str:
        return self.engine.s.models["asr"].get(code, {}).get("name", code)

    def _language_loaded(self, code: str, status: str, error: str | None) -> None:
        if status == "ready":
            self.notice(f"Captions are now in {self._lang_name(code)}.")
        elif status == "failed":
            self.notice(f"Could not load {self._lang_name(code)}: {error}")

    def _install_language(self, code: str) -> None:
        from lcf.asr import languages as L
        name = self.engine.s.models["asr"][code].get("name", code)
        try:
            self.notice(f"Downloading {name} (once)…")
            L.install(self.engine.s, code)
            self.engine.set_language(code, wait=True)
            L.remember(code)
            self.notice(f"Captions are now in {name}.")
        except Exception as e:
            log.exception("installing %s failed", code)
            self.notice(f"Could not install {name}: {e}")

    # ---- websocket ----------------------------------------------------------------------------
    def _check(self, connection, request):
        origin = request.headers.get("Origin")
        if not host_allowed(request.headers.get("Host")):
            return connection.respond(http.HTTPStatus.FORBIDDEN, "bad host\n")
        if not origin_allowed(origin, self.s.server.allowed_origins):
            log.warning("rejected connection from origin %s", origin)
            return connection.respond(http.HTTPStatus.FORBIDDEN, "origin not allowed\n")
        if urlparse(request.path).path not in ("/events", "/ingest", "/"):
            return connection.respond(http.HTTPStatus.NOT_FOUND, "unknown path\n")
        return None

    async def _handler(self, ws) -> None:
        path = urlparse(ws.request.path).path
        if path == "/ingest":
            await self._ingest(ws)
        else:
            await self._events(ws)

    async def _events(self, ws) -> None:
        c = _Client(ws, self.s.server.client_queue)
        self.hub.clients.add(c)
        await ws.send(json.dumps({"type": "hello", "schema": "lcf.v1", "status": self.status()}))
        self.publish_feeds(force=True)
        if self.engine.speakers is not None:           # current speaker names for this new client
            for ev in list(self.engine.speakers.last.values()):
                c.push("names", to_json(ev))
        pump = asyncio.create_task(c.pump())
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                try:
                    req = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                rid = req.get("id")
                try:
                    res = await asyncio.to_thread(self.handle_op, req)
                    c.push("reply", json.dumps({"type": "reply", "id": rid, "ok": True, "result": res}))
                except Exception as e:
                    log.info("op %s failed: %s", req.get("op"), e)
                    c.push("reply", json.dumps({"type": "reply", "id": rid, "ok": False, "error": str(e)}))
        except Exception as e:                     # connection dropped
            log.debug("client gone: %s", e)
        finally:
            pump.cancel()
            self.hub.clients.discard(c)

    async def _ingest(self, ws) -> None:
        from lcf.sources.push import PushSource
        try:
            hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
        except Exception:
            await ws.close(1008, "expected a JSON hello first")
            return
        if int(hello.get("sample_rate", 16000)) != 16000:
            await ws.close(1008, "send 16 kHz mono float32")
            return
        label = f"tab: {str(hello.get('label') or 'browser tab')[:120]}"
        src = PushSource(stream_id="tab", label=label)
        if hello.get("replace", True):
            for f in self.engine.feeds():
                if not f["local"] and not f["detaching"]:
                    self.engine.detach(f["stream_id"])
        sid = await asyncio.to_thread(self.engine.attach, src)   # may wait for a diarizer handover
        self.publish_feeds()
        await ws.send(json.dumps({"type": "attached", "stream_id": sid}))
        log.info("browser tab streaming as %s (%s)", sid, label)
        try:
            async for msg in ws:
                if isinstance(msg, bytes) and len(msg) % 4 == 0:
                    src.push(np.frombuffer(msg, dtype="<f4"))
                elif isinstance(msg, str) and msg.strip() == '{"type":"pause"}':
                    self.engine.set_paused(True, sid)
                elif isinstance(msg, str) and msg.strip() == '{"type":"resume"}':
                    self.engine.set_paused(False, sid)
        except Exception as e:
            log.debug("ingest closed: %s", e)
        finally:
            src.stop()
            self.engine.detach(sid)
            self.publish_feeds()

    async def _feeds_watch(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            self.publish_feeds()

    async def serve(self, ready: threading.Event | None = None) -> None:
        from websockets.asyncio.server import serve
        self.loop = asyncio.get_running_loop()
        self.hub.loop = self.loop
        self._engine_thread = threading.Thread(target=self.engine.run, name="engine", daemon=True)
        self._engine_thread.start()
        host, port = self.s.server.host, self.s.server.port
        async with serve(self._handler, host, port, process_request=self._check,
                         max_size=2 ** 20, max_queue=64) as server:
            self._server = server
            watch = asyncio.create_task(self._feeds_watch())
            log.info("listening on ws://%s:%d", host, port)
            if ready is not None:
                ready.set()
            try:
                while self._engine_thread.is_alive():
                    await asyncio.sleep(0.2)
            finally:
                watch.cancel()
        log.info("engine stopped")

    def stop(self) -> None:
        self.engine.stop()
