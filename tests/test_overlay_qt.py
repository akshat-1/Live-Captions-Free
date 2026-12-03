"""The caption bar and transcript panel build and draw on this OS (offscreen Qt, no display needed).
Skipped when PySide6 isn't installed (`pip install "lcf[overlay]"`)."""
import os
import sys

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication(sys.argv)


def test_caption_bar_states_and_click_through(qapp):
    from PySide6.QtCore import QPoint
    from lcf.overlay.app import CaptionBar, load_conf
    from lcf.overlay.model import CaptionModel
    m = CaptionModel()
    m.connected = True
    bar = CaptionBar(load_conf(), m)
    bar.render()                                         # empty: "Choose what to caption"
    assert bar.passthrough.region is None
    m.on_event({"type": "feeds", "feeds": [{"stream_id": "app", "label": "app: Player", "local": False,
                                             "state": "attached"}]})
    m.on_event({"type": "commit", "seg_id": "a", "stream_id": "app", "speaker": "SPEAKER_01",
                "text": "hello from every operating system", "t0": 0, "t1": 1, "words": [],
                "speaker_conf": 0.9})
    m.on_event({"type": "names", "stream_id": "app", "names": {"SPEAKER_01": {"name": "Alex"}}})
    bar.render()
    bar._update_input()
    pix = bar.grab()
    assert pix.width() > 100 and pix.height() > 20
    if bar.passthrough.available:                        # Windows / macOS: region tracks the grip
        reg = bar.passthrough.region
        assert reg is not None and reg.contains(QPoint(5, 5))
        assert not reg.contains(QPoint(bar.width() // 2, bar.height() // 2)) or bar._pills
        bar.passthrough.tick()
    bar.set_locked(False)
    bar.set_locked(True)
    bar.close()


def test_transcript_panel(qapp):
    from lcf.overlay.transcript import TranscriptPanel
    p = TranscriptPanel()
    p.load([{"seg_id": "a", "stream_id": "s", "speaker": "SPEAKER_01", "text": "Kubernetes rollout",
             "t0": 3.0, "name": "Alex"}])
    p.show_panel()
    p.search.setText("rollout")
    p.render()
    assert "1 of 1" in p.count.text()
    p.hide_panel()


def test_hotkeys_install_is_safe_everywhere(qapp):
    from lcf.overlay import hotkeys
    f = hotkeys.install(qapp, lambda a: None)
    assert (f is not None) == (sys.platform == "win32")
