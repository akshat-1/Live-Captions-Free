"""Typed settings loaded from config/default.toml (+ optional user override file)."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.toml"
MODELS_CONFIG = REPO_ROOT / "config" / "models.toml"


class RuntimeCfg(BaseModel):
    language: str = "en"
    models_dir: str = ""                  # "" = the system's cache folder (lcf.platform.models_dir)
    cuda_lib_dirs: list[str] = Field(default_factory=list)
    vram_limit_mb: int = 4200
    profile: str = "auto"                 # auto | gpu | gpu-lite | cpu (which model runs where)
    keep_language_models: bool = True     # keep models of languages used before (instant switch back)
    max_language_models: int = 2          # ...at most this many loaded at once (the one in use included)
    preload_languages: list[str] = Field(default_factory=list)  # loaded at start, always kept

    @field_validator("models_dir")
    @classmethod
    def _models_default(cls, v: str) -> str:
        from lcf import platform
        return v or str(platform.models_dir())

    @property
    def models_path(self) -> Path:
        return Path(self.models_dir).expanduser()


class AudioCfg(BaseModel):
    sample_rate: int = 16000
    block_ms: int = 20
    ring_seconds: float = 30
    max_drift_ms: float = 20
    drift_window_s: float = 5


class VadCfg(BaseModel):
    threshold_on: float = 0.30
    threshold_off: float = 0.20
    preroll_ms: int = 200
    hangover_ms: int = 300
    min_speech_ms: int = 120


class AsrCfg(BaseModel):
    chunk_ms: int = 160
    tail_pad_ms: int = 480
    max_utterance_s: float = 25
    provider: str = "cuda"
    num_threads: int = 2
    # auto = lcf's own ONNX Runtime runner for NeMo streaming models (exact GPU memory, can share one
    # runtime with the diarizer), sherpa-onnx for the others | ort | sherpa
    engine: str = "auto"
    # greedy_search | modified_beam_search | auto (= beam search when custom vocabulary is on)
    decoding: str = "auto"
    hotwords_score: float = 2.0          # how strongly custom words are preferred


class VocabularyCfg(BaseModel):
    enabled: bool = True
    file: str = ""                       # "" = vocabulary.txt in the config folder (lcf.platform)


class DiarCfg(BaseModel):
    enabled: bool = True
    provider: str = "cuda"
    chunk_len: int = 6
    right_context: int = 7
    fifo_len: int = 188
    spkcache_len: int = 188
    spkcache_update_period: int = 144
    max_speakers: int = 4
    num_threads: int = 2
    speech_threshold: float = 0.5
    process: str = "auto"          # auto | inline | separate (auto: separate when provider = cuda)
    # G2b, CPU diarizer. "auto" = on when the diarizer runs on the CPU.
    vad_gate: str = "off"          # auto | on | off: skip long non-speech stretches
    gate_threshold_on: float = 0.12    # own, more sensitive gate on the voice detector's probability
    gate_threshold_off: float = 0.08
    gate_preroll_ms: int = 300     # kept before speech (a speaker change right after a pause)
    gate_min_skip_s: float = 1.0   # shorter pauses are fed
    pin_cores: str = "auto"        # auto (= diarizer on the CPU, any power source) | on | off: diarizer on performance cores (Linux)
    allow_spinning: str = "auto"   # auto (= on mains power, CPU) | on | off: ONNX Runtime busy-waiting
    safeguard: str = "on"          # on | off: warn when speaker labels fall behind on a live feed and
    max_backlog_s: float = 10.0    # ...skip ahead past this backlog (those words: unknown speaker)


class FusionCfg(BaseModel):
    wait_after_word_ms: int = 300
    max_wait_ms: int = 1500
    hysteresis_ms: int = 400
    segment_gap_ms: int = 700
    relabel_window_s: float = 5
    local_speaker_name: str = "You"
    # G2b: max_wait from the measured diarizer lag, plus a warning when labels fall behind
    # (real-time feeds only). auto = on when the diarizer runs on the CPU | on | off
    adaptive_wait: str = "off"
    # Sure labels (docs/manual/sure-labels-gate.md): a word keeps its speaker only when that
    # speaker holds at least this share of the speaker evidence during the word; other words, and
    # lines containing them, are shown without a speaker. 0 = off (every word gets the best speaker).
    sure_share: float = 0.0
    # Voice check (sure-labels gate, switch b): when a line ends, its voice fingerprint must match its
    # own label's voice best (>= voice_min, voice_margin ahead of every other label) or the line is
    # shown without a speaker. Lines are shown without a speaker until they end. on | off
    voice_check: str = "off"
    voice_min: float = 0.5
    voice_margin: float = 0.05
    voice_min_line_s: float = 1.5     # clean speech in the line needed to check it
    voice_min_label_s: float = 6.0    # sure speech a label needs before it can confirm lines
    # (c) label in doubt: after a failed check, lines of that label too short to check are unlabelled
    # until one of its lines passes again. on | off
    voice_doubt: str = "off"
    # (d) new voices: a checked line far from every known label voice (< new_voice_max) gets a
    # label of its own (a new number) once a second line of the same voice confirms it. on | off
    new_voices: str = "off"
    new_voice_max: float = 0.35
    # (e) with new_voices: lines the cut-off left unlabelled are fingerprinted too (single-voice
    # speech only) and may get a new-voice label - never one of the diarizer's numbers. on | off
    new_voice_unlabelled: str = "off"


class EngineCfg(BaseModel):
    pin_other_threads: str = "off"   # on | off (experimental): speech-model and speaker threads
                                     # on the cores the diarizer doesn't use


class OutputCfg(BaseModel):
    log_dir: str = "logs"
    console: bool = True


class SpeakersCfg(BaseModel):
    """Naming speakers and recognising them in later sessions (voice fingerprints on the CPU)."""
    enabled: bool = True
    model: str = "speaker-emb/nemo_en_titanet_small.onnx"
    threshold: float = 0.45          # cosine similarity to accept a saved voice (strangers < 0.40 in tests)
    margin: float = 0.05             # ...and this far ahead of the second-best saved voice
    first_decision_s: float = 2.0    # clean speech needed before the first recognition attempt...
    early_threshold: float = 0.50    # ...which must clear this stricter bar (2 s: 75% right, 0 wrong)
    update_every_s: float = 6.0      # then re-check / learn after this much more clean speech
    min_piece_s: float = 0.4         # shortest clean piece worth keeping
    clean_other_max: float = 0.3     # "clean" = every other speaker below this probability
    max_profile_weight: int = 30     # saved voice = running mean over at most this many updates
    num_threads: int = 2


class EchoCfg(BaseModel):
    """Mute the microphone while it only hears the call's own audio from the speakers."""
    enabled: bool = True
    threshold: float = 0.7           # envelope correlation that counts as echo (tests: 100% echo
                                     # muted, other voices never; ~15% of talking-over-the-call)
    max_lag_ms: int = 400            # longest speaker -> mic delay searched
    double_talk_ratio: float = 2.0   # mic this much louder than the learned echo = you are talking


class ServerCfg(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765
    client_queue: int = 500               # events buffered per slow client before dropping
    allowed_origins: list[str] = ["moz-extension://*", "chrome-extension://*"]
    sessions_db: str = ""                 # "" = the system's data folder (lcf.platform.data_dir)

    @field_validator("sessions_db")
    @classmethod
    def _db_default(cls, v: str) -> str:
        from lcf import platform
        return v or str(platform.data_dir() / "sessions.db")


class Settings(BaseModel):
    runtime: RuntimeCfg = Field(default_factory=RuntimeCfg)
    audio: AudioCfg = Field(default_factory=AudioCfg)
    vad: VadCfg = Field(default_factory=VadCfg)
    asr: AsrCfg = Field(default_factory=AsrCfg)
    diar: DiarCfg = Field(default_factory=DiarCfg)
    fusion: FusionCfg = Field(default_factory=FusionCfg)
    output: OutputCfg = Field(default_factory=OutputCfg)
    server: ServerCfg = Field(default_factory=ServerCfg)
    speakers: SpeakersCfg = Field(default_factory=SpeakersCfg)
    vocabulary: VocabularyCfg = Field(default_factory=VocabularyCfg)
    echo: EchoCfg = Field(default_factory=EchoCfg)
    engine: EngineCfg = Field(default_factory=EngineCfg)
    models: dict[str, Any] = Field(default_factory=dict)

    def asr_model_entry(self) -> dict[str, Any]:
        lang = self.runtime.language
        entries = self.models.get("asr", {})
        if lang not in entries:
            raise KeyError(f"no ASR model configured for language {lang!r}; known: {sorted(entries)}")
        return entries[lang]


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_settings(override_path: str | Path | None = None, **overrides: Any) -> Settings:
    """Load defaults, then an override TOML (argument, else $LCF_CONFIG), then keyword overrides
    like asr={"provider": "cpu"}."""
    data: dict[str, Any] = {}
    override_path = override_path or os.environ.get("LCF_CONFIG") or None
    if DEFAULT_CONFIG.exists():
        data = tomllib.loads(DEFAULT_CONFIG.read_text())
    if override_path:
        data = _deep_merge(data, tomllib.loads(Path(override_path).read_text()))
    if overrides:
        data = _deep_merge(data, overrides)
    if MODELS_CONFIG.exists():
        data["models"] = tomllib.loads(MODELS_CONFIG.read_text())
    return Settings.model_validate(data)
