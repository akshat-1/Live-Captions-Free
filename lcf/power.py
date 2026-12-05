"""Is the machine on mains power? Used to run the CPU diarizer at full speed (pinned to the
performance cores, ONNX Runtime spinning) only when plugged in (G2b round 2).

Linux: /sys/class/power_supply. Other systems, or a machine without a battery: None ("unknown"),
which callers treat like mains power (the behaviour before power awareness existed)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path("/sys/class/power_supply")


def on_ac(root: Path = ROOT) -> bool | None:
    """True on mains, False on battery, None if unknown (not Linux, no battery, unreadable)."""
    if not sys.platform.startswith("linux") or not root.is_dir():
        return None
    battery, online = False, False
    try:
        for d in root.iterdir():
            try:
                kind = (d / "type").read_text().strip()
            except OSError:
                continue
            if kind == "Battery":
                battery = True
            elif kind in ("Mains", "USB", "USB_PD", "USB_C", "Wireless"):
                try:
                    online = online or (d / "online").read_text().strip() == "1"
                except OSError:
                    continue
    except OSError:
        return None
    if not battery:
        return None
    return online
