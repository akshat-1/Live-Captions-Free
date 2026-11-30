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
