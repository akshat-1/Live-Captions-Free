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


# the live case (2026-12-09): two streams of one browser process; the TV show tab is captioned
APPS = [{"serial": 1726, "pid": 1947, "label": "FireDragon: Lecture 6 - YouTube", "state": "running",
         "app": "firedragon", "title": "Lecture 6 - YouTube"},
        {"serial": 2074, "pid": 1947, "label": "FireDragon: TV Show | Mapple", "state": "running",
         "app": "firedragon", "title": "TV Show | Mapple"}]
FEED = {"stream_id": "app-8", "label": "FireDragon: TV Show | Mapple", "local": False, "state": "attached",
        "pid": 1947, "app": "firedragon", "serial": 2074}


def test_only_the_captioned_stream_is_ticked_not_its_siblings():
    from lcf.overlay.app import captioned_feed
    assert captioned_feed(APPS[1], [FEED]) is FEED
    assert captioned_feed(APPS[0], [FEED]) is None                # same process, other tab
    renamed = dict(FEED, label="FireDragon: another page title")   # the tab's title changed
    assert captioned_feed(APPS[1], [renamed]) is renamed
    old = {k: v for k, v in FEED.items() if k != "serial"}       # a daemon without serials
    assert captioned_feed(APPS[1], [old]) is old and captioned_feed(APPS[0], [old]) is None


def test_picker_ticks_one_source_and_a_ticked_source_unticks(qapp):
    from types import SimpleNamespace
    from lcf.overlay.app import App, styled_menu
    from lcf.overlay.model import CaptionModel
    model = CaptionModel()
    model.connected = True
    model.on_event({"type": "feeds", "feeds": [FEED]})
    sent = []

    class Fake(SimpleNamespace):              # menu callbacks this test doesn't click: no-ops
        def __getattr__(self, name):
            return lambda *a, **k: None
    fake = Fake(model=model, sources={"apps": APPS, "mics": []}, notice_action=None,
                           client=SimpleNamespace(request=lambda op, cb=None: sent.append(op)),
                           conf={}, tracker=SimpleNamespace(available=False),
                           panel=SimpleNamespace(isVisible=lambda: False),
                           bar=SimpleNamespace(isVisible=lambda: True, resize_text=lambda s: None),
                           qapp=qapp, _short=App._short)
    fake.attach = lambda req: sent.append(dict(req, op="attach"))
    m = styled_menu()
    App.build_menu(fake, m)
    acts = {a.text(): a for a in m.actions()}
    lecture = acts["Firedragon  ·  Lecture 6 - YouTube"]
    show = acts["Firedragon  ·  TV Show | Mapple"]
    assert show.isChecked() and not lecture.isChecked()
    show.trigger()                                              # click the ticked source: stop it
    assert sent[-1] == {"op": "detach", "stream_id": "app-8"}
    lecture.trigger()                                           # click the other one: caption it
    assert sent[-1] == {"op": "attach", "kind": "app", "target": "1726"}
    assert not any("TV Show" in a.text() and a is not show for a in m.actions())   # not listed twice


def test_dragging_follows_the_pointer_while_captions_change(qapp, monkeypatch):
    """The live bug (2026-12-09): the bar sprang back and needed several tries to move, while
    captions kept arriving. Pointer positions are given relative to the bar, as a Wayland layer
    surface gets them, and a caption line arrives mid-drag (the bar grows)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from lcf.overlay import app as A
    from lcf.overlay.app import load_conf
    clock = iter(i * 0.05 for i in range(10 ** 6))
    monkeypatch.setattr(A.time, "monotonic", lambda: next(clock))
    bar = _captioning_bar(load_conf())
    bar._move_by(-300, -200)                                 # start somewhere in the middle
    start = bar.pos()
    grab = QPointF(10, bar.height() - 8)                     # on the grip, near the bottom
    pointer = QPointF(start) + grab                          # where the pointer is on the screen

    def ev(kind, at):
        local = at - QPointF(bar.pos())                      # relative to where the bar is now
        return QMouseEvent(kind, local, at, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
    bar.mousePressEvent(ev(QMouseEvent.MouseButtonPress, pointer))
    for i in range(20):
        pointer += QPointF(6, 4)                             # down and to the right
        if i == 8:                                           # a second caption line arrives
            bar.model.on_event({"type": "commit", "seg_id": "b", "stream_id": "app", "speaker": "SPEAKER_02",
                                "text": "a second line that makes the bar taller", "t0": 1, "t1": 2,
                                "words": [], "speaker_conf": 0.9})
            bar.render()
        bar.mouseMoveEvent(ev(QMouseEvent.MouseMove, pointer))
    bar.mouseReleaseEvent(ev(QMouseEvent.MouseButtonRelease, pointer))
    # the grabbed point (measured from the bar's bottom edge) is under the pointer again
    assert bar.x() == start.x() + 120
    assert bar.geometry().bottom() == (start.y() + grab.y() + 80) + (bar.height() - grab.y()) - 1 \
        or abs((bar.y() + bar.height()) - (pointer.y() + 8)) <= 1
    bar.close()
