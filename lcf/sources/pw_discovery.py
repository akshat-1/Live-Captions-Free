"""List the apps currently playing audio (and the microphones) from PipeWire's ``pw-dump`` JSON."""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class PwNode:
    node_id: int
    serial: int
    media_class: str            # "Stream/Output/Audio" (an app playing) or "Audio/Source" (mic)
    node_name: str
    app_name: str
    pid: int | None
    binary: str
    media_name: str             # e.g. tab title / "YouTube"
    state: str                  # running / idle / suspended

    @property
    def label(self) -> str:
        who = self.app_name or self.node_name
        return f"{who}: {self.media_name}" if self.media_name else who

    def matches(self, selector: str) -> bool:
        """Selector may be a serial, node id, PID, or (case-insensitive) app / binary / node name."""
        s = selector.strip().lower()
        if s.isdigit():
            n = int(s)
            return n in (self.serial, self.node_id) or (self.pid is not None and n == self.pid)
        return any(s and s in (x or "").lower() for x in (self.app_name, self.binary, self.node_name))


def parse_pw_dump(objects: list[dict]) -> tuple[list[PwNode], dict[str, str]]:
    nodes: list[PwNode] = []
    defaults: dict[str, str] = {}
    for o in objects:
        if o.get("type") == "PipeWire:Interface:Metadata" and \
                (o.get("props") or {}).get("metadata.name") == "default":
            for m in o.get("metadata") or []:
                v = m.get("value")
                if isinstance(v, dict) and "name" in v:
                    defaults[m.get("key", "")] = v["name"]
        if o.get("type") != "PipeWire:Interface:Node":
            continue
        info = o.get("info") or {}
        p = info.get("props") or {}
        mc = p.get("media.class", "")
        if mc not in ("Stream/Output/Audio", "Audio/Source"):
            continue
        pid = p.get("application.process.id")
        try:
            pid = int(pid) if pid is not None else None
        except (TypeError, ValueError):
            pid = None
        nodes.append(PwNode(
            node_id=int(o["id"]), serial=int(p.get("object.serial", o["id"])), media_class=mc,
            node_name=p.get("node.name", ""), app_name=p.get("application.name", ""), pid=pid,
            binary=p.get("application.process.binary", ""), media_name=p.get("media.name", ""),
            state=str(info.get("state", "")),
        ))
    return nodes, defaults


def snapshot(timeout: float = 3.0) -> tuple[list[PwNode], dict[str, str]]:
    out = subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=timeout, check=True)
    return parse_pw_dump(json.loads(out.stdout))


def list_apps(own_pids: set[int] | None = None) -> list[PwNode]:
    """Apps currently playing audio (excluding our own helper processes)."""
    nodes, _ = snapshot()
    own = own_pids or set()
    return [n for n in nodes if n.media_class == "Stream/Output/Audio" and n.pid not in own]


def list_mics() -> tuple[list[PwNode], str | None]:
    nodes, defaults = snapshot()
    return [n for n in nodes if n.media_class == "Audio/Source"], defaults.get("default.audio.source")


def find_app(selector: str) -> PwNode | None:
    """Best match for selector, preferring nodes that are actually running."""
    cands = [n for n in list_apps() if n.matches(selector)]
    cands.sort(key=lambda n: (n.state != "running", -n.serial))
    return cands[0] if cands else None
