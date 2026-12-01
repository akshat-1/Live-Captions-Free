"""Gate 3 recorder: watch a running lcf-daemon during a live session (browser video, call...).

Connects to /events like any other client and records, every second: GPU memory, RAM, lag per
feed, feeds attached, caption lines and dropped audio. Optionally drives a scripted hot-switch
sequence and times each switch (request -> feed attached, and -> first words on the new feed).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class LiveLog:
    t0: float = field(default_factory=time.monotonic)
    vram: list[float] = field(default_factory=list)
    rss: list[float] = field(default_factory=list)
    lag: list[float] = field(default_factory=list)
    dropped: dict[str, int] = field(default_factory=dict)
    commits: set[str] = field(default_factory=set)
    feeds_seen: list[str] = field(default_factory=list)
    switches: list[dict] = field(default_factory=list)
    rss_t: list[tuple[float, float]] = field(default_factory=list)

    def on_event(self, m: dict) -> None:
        t = m.get("type")
        if t == "status":
            if m.get("state") == "attached":
                self.lag.append(float(m.get("lag_ms", 0)))
            self.vram.append(float(m.get("vram_mb", 0)))
            self.rss.append(float(m.get("rss_mb", 0)))
            self.rss_t.append((time.monotonic() - self.t0, float(m.get("rss_mb", 0))))
            sid = (m.get("detail") or {}).get("stream", m.get("feed", ""))
            self.dropped[sid] = max(self.dropped.get(sid, 0), int(m.get("dropped_blocks", 0)))
        elif t == "commit":
            self.commits.add(m["seg_id"])
        elif t == "feeds":
            for f in m.get("feeds", []):
                if f["label"] not in self.feeds_seen:
                    self.feeds_seen.append(f["label"])

    def rss_growth_mb(self, skip_s: float = 60.0) -> float:
        """RAM change from the first minute to the end (start-up allocations excluded)."""
        pts = [(t, r) for t, r in self.rss_t if t >= skip_s and r > 0]
        if len(pts) < 10:
            return float("nan")
        k = max(3, len(pts) // 10)
        return float(np.median([r for _, r in pts[-k:]]) - np.median([r for _, r in pts[:k]]))


def _pct(v: list[float], q: float) -> float:
    return float(np.percentile(v, q)) if v else float("nan")


def run(port: int, minutes: float, switches: list[dict] | None = None, switch_every_s: float = 60.0,
        on_tick=None) -> LiveLog:
    from websockets.sync.client import connect
    log = LiveLog()
    end = log.t0 + minutes * 60
    queue = list(switches or [])
    next_switch = log.t0 + 10 if queue else None
    pending: dict | None = None
    rid = 100
    with connect(f"ws://127.0.0.1:{port}/events", open_timeout=5, max_size=2 ** 22) as ws:
        json.loads(ws.recv(timeout=5))                     # hello
        last_tick = 0.0
        while time.monotonic() < end:
            now = time.monotonic()
            if pending is not None and "t_reply" in pending and next_switch is not None and now >= next_switch:
                log.switches.append(pending)       # no speech on that feed before the next switch
                pending = None
            if next_switch is not None and now >= next_switch and pending is None and queue:
                req = queue.pop(0)
                rid += 1
                pending = {"req": req, "id": rid, "t_req": now}
                ws.send(json.dumps(dict(req, op="attach", id=rid)))
                next_switch = now + switch_every_s if queue else None
            try:
                m = json.loads(ws.recv(timeout=0.5))
            except TimeoutError:
                m = None
            if m is not None:
                log.on_event(m)
                if pending is not None:
                    if m.get("type") == "reply" and m.get("id") == pending["id"]:
                        pending["t_reply"] = time.monotonic()
                        pending["ok"] = m.get("ok")
                        pending["stream_id"] = (m.get("result") or {}).get("stream_id")
                        pending["error"] = m.get("error")
                        if not m.get("ok"):
                            log.switches.append(pending)
                            pending = None
                    elif (m.get("type") in ("tentative", "commit") and m.get("text")
                          and pending.get("stream_id") and m.get("stream_id") == pending["stream_id"]):
                        pending["t_words"] = time.monotonic()
                        log.switches.append(pending)
                        pending = None
            if on_tick and now - last_tick >= 30:
                last_tick = now
                on_tick(log)
        if pending is not None:
            log.switches.append(pending)
    return log


def gate3_rows(log: LiveLog, vram_limit: float, minutes: float) -> list[tuple[str, str, bool | None]]:
    dur = (time.monotonic() - log.t0) / 60
    rows: list[tuple[str, str, bool | None]] = []
    rows.append(("live session length", f"{dur:.1f} min, feeds: {'; '.join(log.feeds_seen) or 'none'}",
                 dur >= minutes * 0.98 and bool(log.feeds_seen)))
    rows.append((f"peak GPU memory <= {vram_limit:.0f} MB", f"{max(log.vram or [0]):.0f} MB",
                 max(log.vram or [0]) <= vram_limit))
    rows.append(("engine lag p95 < 300 ms", f"p95 {_pct(log.lag, 95):.0f} ms, max {max(log.lag or [0]):.0f} ms",
                 bool(log.lag) and _pct(log.lag, 95) < 300))
    drops = sum(log.dropped.values())
    rows.append(("lost audio", f"{drops} blocks of 20 ms", drops == 0))
    g = log.rss_growth_mb()
    rows.append(("RAM flat (growth after the 1st minute)", f"{g:+.0f} MB (peak {max(log.rss or [0]):.0f} MB)",
                 None if g != g else g < 100))
    rows.append(("caption lines", f"{len(log.commits)}", len(log.commits) > 0))
    if log.switches:
        ok = [s for s in log.switches if s.get("ok")]
        att = [s["t_reply"] - s["t_req"] for s in ok if "t_reply" in s]
        words = [s["t_words"] - s["t_req"] for s in ok if "t_words" in s]
        rows.append(("hot-switch: feed attached < 1 s", f"{len(ok)}/{len(log.switches)} switches ok, max "
                     f"{max(att or [float('nan')]):.2f} s", len(ok) == len(log.switches) and max(att or [9]) < 1.0))
        rows.append(("hot-switch: first words on new feed", f"median {np.median(words) if words else float('nan'):.1f} s "
                     f"({len(words)} with speech)", None))
    return rows
