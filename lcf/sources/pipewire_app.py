"""Mode B: capture exactly one application's audio (and, separately, the microphone) via PipeWire.

``pw-record --target <serial>`` links a private capture stream to that app's output ports only, so
system notification sounds and other apps are never mixed in. ``node.dont-reconnect`` stops
WirePlumber from silently re-linking us to some other device (e.g. the mic) if the app goes away.

If the app / tab closes, the source reports "detached", keeps polling, and re-attaches to the next
stream from an app with the same name.
"""
from __future__ import annotations

import logging
import threading

from lcf.sources import pw_discovery
from lcf.sources.base import SubprocessPCMSource

log = logging.getLogger(__name__)


def pw_record_cmd(target: str | None, latency_ms: int = 20, extra_props: str = "") -> list[str]:
    props = "{ node.dont-reconnect = true media.role = Production node.name = lcf-capture " \
            + extra_props + " }"
    cmd = ["pw-record", "--rate", "16000", "--channels", "1", "--format", "f32", "--raw",
           "--latency", f"{latency_ms}ms", "-P", props]
    if target is not None:
        cmd += ["--target", str(target)]
    return cmd + ["-"]


class PipeWireAppSource(SubprocessPCMSource):
    restart_on_exit = True
    restart_delay_s = 1.0
    poll_s = 1.0

    def __init__(self, selector: str, stream_id: str = "app", block_ms: int = 20,
                 tab_title: str | None = None, browser: str = "") -> None:
        super().__init__(stream_id=stream_id, channel="remote",
                         label=f"tab: {tab_title}" if tab_title else f"app: {selector}",
                         block_ms=block_ms, pace=0.0, realtime=True)
        self.selector = selector
        self.tab_title, self.browser = tab_title, browser
        self.node: pw_discovery.PwNode | None = None
        self._watch: threading.Thread | None = None

    def command(self) -> list[str]:
        node = pw_discovery.find_app(self.selector)
        if node is None and self.tab_title:             # tab's stream re-created (reload / seek)
            node, _ = pw_discovery.find_tab(self.tab_title, self.browser)
        elif node is None and self.node is not None:    # same app name, new stream (tab reload)
            node = pw_discovery.find_app(self.node.app_name or self.node.binary)
        if node is None:
            raise OSError(f"no application matching {self.selector!r} is playing audio")
        self.node = node
        self.label = node.label
        return pw_record_cmd(str(node.serial))

    def start(self, on_block, on_state=lambda s, d: None) -> None:  # type: ignore[override]
        super().start(on_block, on_state)
        self._watch = threading.Thread(target=self._watch_target, name=f"pwwatch-{self.stream_id}",
                                       daemon=True)
        self._watch.start()

    def _watch_target(self) -> None:
        """If the captured node disappears, kill pw-record so the restart loop re-resolves."""
        while not self._stop.wait(self.poll_s):
            node, proc = self.node, self._proc
            if node is None or proc is None or proc.poll() is not None:
                continue
            try:
                nodes, _ = pw_discovery.snapshot()
            except Exception as e:  # pw-dump hiccup: try again next tick
                log.debug("pw-dump failed: %s", e)
                continue
            if not any(n.serial == node.serial for n in nodes):
                log.info("[%s] target %s disappeared; detaching", self.stream_id, node.label)
                proc.terminate()


class MicSource(SubprocessPCMSource):
    """The user's own microphone as a separate, isolated stream (always labelled as the user)."""
    restart_on_exit = True

    def __init__(self, target: str | None = None, stream_id: str = "mic", block_ms: int = 20) -> None:
        super().__init__(stream_id=stream_id, channel="local", label=f"mic: {target or 'default'}",
                         block_ms=block_ms, pace=0.0, realtime=True)
        self.target = target

    def command(self) -> list[str]:
        return pw_record_cmd(self.target)
