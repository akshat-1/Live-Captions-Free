from lcf.sources.pw_discovery import parse_pw_dump

DUMP = [
    {"id": 52, "type": "PipeWire:Interface:Node", "info": {"state": "running", "props": {
        "media.class": "Audio/Sink", "node.name": "speakers", "object.serial": 52}}},
    {"id": 54, "type": "PipeWire:Interface:Node", "info": {"state": "suspended", "props": {
        "media.class": "Audio/Source", "node.name": "alsa_input.mic", "object.serial": 54}}},
    {"id": 90, "type": "PipeWire:Interface:Node", "info": {"state": "running", "props": {
        "media.class": "Stream/Output/Audio", "node.name": "Firefox", "object.serial": 230,
        "application.name": "Firefox", "application.process.id": "1997",
        "application.process.binary": "firefox", "media.name": "YouTube"}}},
    {"id": 7, "type": "PipeWire:Interface:Metadata", "props": {"metadata.name": "default"},
     "metadata": [{"key": "default.audio.source", "value": {"name": "alsa_input.mic"}}]},
]


def test_parse_lists_apps_and_mics_and_defaults():
    nodes, defaults = parse_pw_dump(DUMP)
    kinds = sorted((n.media_class, n.node_name) for n in nodes)
    assert kinds == [("Audio/Source", "alsa_input.mic"), ("Stream/Output/Audio", "Firefox")]
    assert defaults["default.audio.source"] == "alsa_input.mic"
    app = next(n for n in nodes if n.media_class.startswith("Stream"))
    assert app.serial == 230 and app.pid == 1997 and app.label == "Firefox: YouTube"


def test_selectors():
    nodes, _ = parse_pw_dump(DUMP)
    app = next(n for n in nodes if n.media_class.startswith("Stream"))
    for sel in ("firefox", "FIRE", "1997", "230", "90"):
        assert app.matches(sel)
    assert not app.matches("zoom")


def _node(serial, app, name, state="running"):
    from lcf.sources.pw_discovery import PwNode
    return PwNode(node_id=serial, serial=serial, media_class="Stream/Output/Audio", node_name=app,
                  app_name=app, pid=100, binary=app.lower(), media_name=name, state=state)


def test_find_tab_prefers_title_then_only_running_stream():
    from lcf.sources.pw_discovery import find_tab
    nodes = [_node(1, "Firefox", "(3) Talk about cats - YouTube", "idle"),
             _node(2, "Firefox", "AudioStream"),
             _node(3, "FireDragon", "YouTube")]
    # exact title (unread-count prefix ignored), even when that stream is idle (paused video)
    m, _ = find_tab("Talk about cats - YouTube", "Firefox", nodes)
    assert m.serial == 1
    # unknown title: the browser's only running stream (Firefox named it "AudioStream")
    m, _ = find_tab("Team call - Google Meet", "Firefox", nodes)
    assert m.serial == 2
    # FireDragon named its stream just "YouTube": weak match, but it's the only running one
    m, _ = find_tab("Lecture 1 - YouTube", "FireDragon", nodes)
    assert m.serial == 3


def test_find_tab_refuses_to_guess_between_streams():
    from lcf.sources.pw_discovery import find_tab
    nodes = [_node(1, "Firefox", "AudioStream"), _node(2, "Firefox", "AudioStream")]
    m, cands = find_tab("Some page", "Firefox", nodes)
    assert m is None and {c.serial for c in cands} == {1, 2}
    m, _ = find_tab("Paused other tab", "Firefox", [_node(5, "Firefox", "Different tab", "idle")])
    assert m is None


def test_app_selector_matches_stream_title_too():
    n = _node(7, "mpv", "lcf-gate3")
    assert n.matches("lcf-gate3") and n.matches("MPV") and n.matches("7") and not n.matches("vlc")
