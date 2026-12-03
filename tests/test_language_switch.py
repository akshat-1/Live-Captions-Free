"""Switching caption language: new models load in the background (the current language keeps
captioning), loaded models are kept so switching back is instant, old ones are unloaded."""
import threading
import time

import pytest

from lcf.asr import languages as L
from lcf.config import load_settings
from lcf.engine import Engine
from lcf.sinks.jsonl import MemorySink
from tests.test_hot_switch import FakeASR, FakeDiar, FakeVAD


class NamedASR(FakeASR):
    def __init__(self, code):
        self.name = code


@pytest.fixture
def eng(monkeypatch):
    monkeypatch.setattr(L, "installed", lambda s, code: True)
    gate = threading.Event()
    built = []

    def build(self, settings):
        code = settings.runtime.language
        built.append(code)
        if code != "en":
            assert gate.wait(5)                 # "loading" until the test opens the gate
        return NamedASR(code)

    monkeypatch.setattr(Engine, "_build_asr", build)
    s = load_settings()
    e = Engine(s, [], [MemorySink()], asr=NamedASR("en"), diar_factory=FakeDiar, vad_factory=FakeVAD,
               persistent=True)
    e.gate, e.built, e.events = gate, built, []
    e.on_language = lambda code, status, err: e.events.append((code, status))
    yield e
    gate.set()
    e.stop()


def _wait(cond, timeout=5.0):
    t = time.monotonic()
    while not cond():
        if time.monotonic() - t > timeout:
            return False
        time.sleep(0.01)
    return True


def test_switch_loads_in_background_and_old_language_keeps_captioning(eng):
    assert eng.set_language("de") == "loading"
    assert eng.asr.name == "en" and eng.s.runtime.language == "en"   # still captioning in English
    assert eng.set_language("de") == "loading"                       # asked twice: loaded once
    eng.gate.set()
    assert _wait(lambda: eng.asr.name == "de")
    assert eng.s.runtime.language == "de"
    assert eng.events == [("de", "ready")]
    assert eng.built.count("de") == 1


def test_switch_back_is_instant_and_old_models_are_unloaded(eng):
    eng.gate.set()
    eng.set_language("de")
    assert _wait(lambda: eng.asr.name == "de")
    assert eng.set_language("en") == "ready" and eng.asr.name == "en"     # cached: no loading
    assert eng.set_language("de") == "ready" and eng.asr.name == "de"
    eng.set_language("es")
    assert _wait(lambda: eng.asr.name == "es")
    assert eng.languages_loaded == ["de", "es"]       # max_language_models = 2: English unloaded
    assert eng.built.count("en") == 0 and eng.built.count("de") == 1


def test_not_keeping_models_frees_the_previous_language(eng):
    eng.s.runtime.keep_language_models = False
    eng.gate.set()
    eng.set_language("de")
    assert _wait(lambda: eng.asr.name == "de")
    assert eng.languages_loaded == ["de"]             # English freed once German was ready
    assert eng.set_language("en") == "loading"        # so switching back loads it again


def test_last_request_wins(eng):
    assert eng.set_language("de") == "loading"
    assert eng.set_language("es") == "loading"
    eng.gate.set()
    assert _wait(lambda: "de" in eng.languages_loaded and "es" in eng.languages_loaded)
    assert _wait(lambda: eng.asr.name == "es")
    assert ("de", "ready") not in eng.events           # de finished loading but was not switched to


def test_preload_makes_the_first_switch_instant(eng):
    assert eng.preload_languages(["de", "xx"]) == ["de"]    # unknown codes are skipped
    eng.gate.set()
    assert _wait(lambda: "de" in eng.languages_loaded)
    assert eng.asr.name == "en"                              # preloading does not switch
    assert eng.set_language("de") == "ready" and eng.asr.name == "de"


def test_wait_loads_before_returning(eng):
    eng.gate.set()
    assert eng.set_language("de", wait=True) == "ready"
    assert eng.asr.name == "de" and eng.events == []        # no background notice for waited loads
