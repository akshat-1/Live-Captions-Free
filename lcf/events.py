"""Caption event schema (lcf.v1) shared by the engine, sinks, overlay and browser extension.

All times are *session seconds* (monotonic, 0 = engine start). Consumers must ignore unknown fields.
Run ``python -m lcf.events > schema/lcf.v1.json`` to export the JSON Schema for non-Python clients.
"""
from __future__ import annotations

import json
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

SCHEMA = "lcf.v1"


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore")
    schema_: Literal["lcf.v1"] = Field(default=SCHEMA, alias="schema")
    seq: int = 0                 # monotonically increasing per engine session
    t_emit: float = 0.0          # session seconds when the engine emitted this event


class Word(BaseModel):
    w: str
    t0: float
    t1: float
    speaker: str | None = None
    guessed: bool | None = None   # committed words: speaker guessed at max_wait when first shown
    unknown: bool | None = None   # committed words: the diarizer skipped this audio (SPEAKER_??)
    share: float | None = None    # committed words: the shown speaker's share of the evidence (0-1)
    unsure: bool | None = None    # committed words: not sure who spoke (SPEAKER_??, no label shown)


class Tentative(_Base):
    """Fast, unconfirmed text for the utterance currently being spoken (replaces the previous one)."""
    type: Literal["tentative"] = "tentative"
    stream_id: str
    utt_id: str
    text: str
    words: list[Word] = Field(default_factory=list)


class Activity(_Base):
    """Someone started / stopped talking on this stream (voice detector), before any words exist.
    UIs show a "speaking…" marker until Tentative text arrives. speaker_hint is set only when the
    speaker is certain (the local microphone = the user); for remote audio it is None because the
    diarizer cannot know a new voice at onset."""
    type: Literal["activity"] = "activity"
    stream_id: str
    utt_id: str
    state: Literal["start", "end"]
    t_speech: float              # session seconds where speech was detected (start) / ended (end)
    speaker_hint: str | None = None


class Commit(_Base):
    """Final text for one caption line, with its speaker."""
    type: Literal["commit"] = "commit"
    stream_id: str
    seg_id: str
    speaker: str
    speaker_conf: float
    text: str
    words: list[Word]
    t0: float
    t1: float
    utt_id: str | None = None
    final: bool | None = None       # the line is complete (no more words will be added)
    pending: bool | None = None     # voice check: speaker not decided yet (shown without one)
    voice: dict | None = None       # voice check result: {"checked", "own", "next", "clean_s", "ok"}


class Relabel(_Base):
    """The diarizer changed its mind: these recently committed lines belong to another speaker."""
    type: Literal["relabel"] = "relabel"
    seg_ids: list[str]
    old_speaker: str
    new_speaker: str


class Status(_Base):
    """Health/telemetry, about once per second."""
    type: Literal["status"] = "status"
    feed: str
    state: Literal["starting", "attached", "detached", "paused", "stopped"]
    lag_ms: float = 0.0
    vram_mb: float = 0.0
    rss_mb: float = 0.0
    dropped_blocks: int = 0
    detail: dict[str, float | int | str] = Field(default_factory=dict)


class SpeakerName(BaseModel):
    name: str
    profile_id: str
    score: float = 0.0               # similarity to the saved voice (1.0 when named by the user)
    source: Literal["user", "auto"] = "auto"


class SpeakerNames(_Base):
    """Display names for a stream's diarizer labels (SPEAKER_01 -> "Alex"). Captions keep their
    SPEAKER_xx labels; UIs and exports show the name. Sent whenever the mapping changes."""
    type: Literal["names"] = "names"
    stream_id: str
    names: dict[str, SpeakerName] = Field(default_factory=dict)
    # None: for every line of the stream. A time (session s): only for lines starting at or after
    # it; earlier lines keep their names (after the diarizer skipped ahead; lcf.names)
    valid_from: float | None = None


class FeedInfo(BaseModel):
    stream_id: str
    label: str
    local: bool = False
    state: str = "attached"
    pid: int | None = None          # process playing the audio (lets the overlay dock to its window)
    app: str = ""                   # its application / binary name, e.g. "firedragon", "mpv"
    mic: str | None = None          # local feeds: the PipeWire source name (None = default mic)
    serial: int | None = None       # app feeds: the audio stream captured (as in the `list` op's apps);
                                    # one process can play several streams (browser tabs)


class Feeds(_Base):
    """The feeds currently attached (sent by the daemon when they change and to new clients)."""
    type: Literal["feeds"] = "feeds"
    feeds: list[FeedInfo] = Field(default_factory=list)
    session_id: str | None = None


Event = Annotated[Union[Activity, Tentative, Commit, Relabel, Status, Feeds, SpeakerNames],
                  Field(discriminator="type")]
_adapter: TypeAdapter[Event] = TypeAdapter(Event)


def to_json(ev: _Base) -> str:
    return ev.model_dump_json(by_alias=True)


def from_json(raw: str | bytes):
    return _adapter.validate_json(raw)


def json_schema() -> dict:
    return _adapter.json_schema(by_alias=True)


if __name__ == "__main__":
    print(json.dumps(json_schema(), indent=2))
