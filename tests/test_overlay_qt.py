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


@pytest.fixture(autouse=True)
def own_settings(tmp_path, monkeypatch):
    """Never read or write the user's real overlay settings."""
    from lcf.overlay import app
    monkeypatch.setattr(app, "CONF", tmp_path / "overlay.json")
    return tmp_path / "overlay.json"


def _captioning_bar(conf):
    """A bar showing a caption line (full width, not the compact pill)."""
    from lcf.overlay.app import CaptionBar
    from lcf.overlay.model import CaptionModel
    m = CaptionModel()
    m.connected = True
    m.on_event({"type": "feeds", "feeds": [{"stream_id": "app", "label": "app: Player", "local": False,
                                             "state": "attached"}]})
    m.on_event({"type": "commit", "seg_id": "a", "stream_id": "app", "speaker": "SPEAKER_01",
                "text": "hello", "t0": 0, "t1": 1, "words": [], "speaker_conf": 0.9})
    bar = CaptionBar(conf, m)
    bar.render()
    return bar


def test_the_bar_is_free_floating_and_moves_anywhere_on_the_screen(qapp, own_settings):
    import json
    from lcf.overlay.app import load_conf
    # settings saved by 0.2.2 and earlier carry "dock": true although nobody chose it
    own_settings.write_text(json.dumps({"dock": True, "dock_lift": 0.07, "bottom": 90, "left": None}))
    conf = load_conf()
    assert "dock" not in conf and conf["follow_window"] is False
    bar = _captioning_bar(conf)
    scr = bar._screen()
    before = bar.pos()
    bar.set_dock((100, 100, 300, 200, False))            # the captioned app's window shows up...
    assert bar.pos() == before                           # ...and the bar stays where it was
    bar._move_by(-5000, -5000)                           # drag far up and left: the screen's corner
    assert (bar.x(), bar.y()) == (scr.x(), scr.y())
    bar._move_by(5000, 5000)                             # far down and right: the opposite corner
    assert bar.geometry().right() == scr.right() and bar.geometry().bottom() == scr.bottom()
    bar._move_by(-200, -150)                             # and anywhere in between, both directions
    assert bar.geometry().right() == scr.right() - 200 and bar.geometry().bottom() == scr.bottom() - 150
    bar.close()


def test_following_the_window_keeps_the_offset_and_can_leave_the_window(qapp):
    from lcf.overlay.app import load_conf
    conf = load_conf()
    conf["follow_window"] = True
    bar = _captioning_bar(conf)
    scr = bar._screen()
    win = (200, 150, 300, 200, False)
    bar.set_dock(win)
    assert bar.width() <= 300 and bar.x() == scr.x() + 200 + (300 - bar.width()) // 2
    x0 = bar.x()
    bar.set_dock((250, 150, 300, 200, False))            # the window moves: the bar follows
    assert bar.x() == x0 + 50
    bar._move_by(-5000, -5000)                           # dragged outside the window, to the corner
    assert (bar.x(), bar.y()) == (scr.x(), scr.y())
    bar.set_dock((260, 150, 300, 200, False))            # keeps that offset as the window moves
    assert bar.x() == scr.x() + 10
    bar.set_follow(False)                                # off: back to the free position
    assert not bar.conf["follow_window"]
    bar.close()


def test_caption_bar_states_and_click_through(qapp):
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
    assert not bar.passthrough.available                 # offscreen: never touch native handles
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
