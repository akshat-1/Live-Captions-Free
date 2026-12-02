"""Where is lcf-daemon listening? (stdlib only: also used by the overlay on the system Python)

The daemon prefers port 8765 but takes the next free one (up to 8784) when another program holds
it, and records its choice in $XDG_RUNTIME_DIR/lcf/daemon.json. Clients read that file; browser
extensions, which can't read files, probe the same range and accept only a server whose first
message is lcf-daemon's hello.
"""
from __future__ import annotations

import json
import os
import socket
import tempfile
from pathlib import Path

DEFAULT_PORT = 8765
PORT_RANGE = range(8765, 8785)


def runtime_file() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()
    return Path(base) / "lcf" / "daemon.json"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def read() -> int | None:
    """Port of the running daemon, or None if none is recorded / it has exited."""
    try:
        d = json.loads(runtime_file().read_text())
        return int(d["port"]) if _alive(int(d["pid"])) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write(port: int) -> None:
    f = runtime_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"port": port, "pid": os.getpid()}))


def clear() -> None:
    try:
        d = json.loads(runtime_file().read_text())
        if int(d.get("pid", -1)) == os.getpid():
            runtime_file().unlink()
    except (OSError, ValueError):
        pass


def port_free(host: str, port: int) -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def is_lcf_daemon(host: str, port: int, timeout: float = 2.0) -> bool:
    """True if an lcf-daemon answers on this port (minimal WebSocket handshake + hello)."""
    import base64
    try:
        with socket.create_connection((host, port), timeout=timeout) as s:
            key = base64.b64encode(os.urandom(16)).decode()
            s.sendall((f"GET /events HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
                       f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
            data = b""
            while b'"lcf.v1"' not in data and len(data) < 65536:
                chunk = s.recv(4096)
                if not chunk:
                    break
                data += chunk
            return b" 101 " in data.split(b"\r\n", 1)[0] and b'"lcf.v1"' in data
    except OSError:
        return False


def client_port(explicit: int | None = None, configured: int = DEFAULT_PORT) -> int:
    return explicit or read() or configured
