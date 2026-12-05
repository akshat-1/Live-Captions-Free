"""Milestone gates.

Gate 1 (ingest): capture runs for N minutes with no dropped audio, flat memory, a stable clock,
                 and (isolation test) no audio from other apps leaking into an app capture.
Gate 2 (asr-diar): real-time replay of a multi-speaker clip -> first-text latency, commit latency,
                 word-speaker accuracy, lag, VRAM; plus a silence+music clip -> zero words.
"""
from __future__ import annotations

import logging
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from lcf.bench import metrics as M
from lcf.events import Status
from lcf.clock import SessionClock, StreamTimeline
from lcf.engine import rss_mb
from lcf.ringbuf import RingBuffer

log = logging.getLogger(__name__)
SR = 16000


# ---------------------------------------------------------------------------------------------
# Gate 1
# ---------------------------------------------------------------------------------------------
def run_ingest(sources: list, seconds: float, settings, keep_audio_s: float = 0.0) -> dict:
    """Capture only (no ML): ring buffers + timelines + a fake slow reader, like the engine."""
    clock = SessionClock()
    res: dict = {"seconds": seconds, "streams": {}}
    state: dict = {}
    for src in sources:
        rb = RingBuffer(int(settings.audio.ring_seconds * SR))
        tl = StreamTimeline(clock, SR, settings.audio.max_drift_ms / 1000,
                            settings.audio.drift_window_s, realtime=src.realtime)
        st = {"rb": rb, "tl": tl, "cursor": 0, "dropped": 0, "blocks": 0, "states": [],
              "first_arrival": None, "last_arrival": None, "samples": 0, "keep": [], "kept": 0}
        state[src.stream_id] = st

        def on_block(b, st=st):
            start = st["rb"].write(b.samples)
            st["tl"].on_block(start, b.samples.shape[0], b.arrival_ns)
            st["blocks"] += 1
            st["samples"] += b.samples.shape[0]
            st["first_arrival"] = st["first_arrival"] or b.arrival_ns
            st["last_arrival"] = b.arrival_ns

        def on_state(s, d, st=st):
            st["states"].append((round(clock.seconds(), 2), s, d))
        src.start(on_block, on_state)

    rss: list[tuple[float, float]] = []
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        for sid, st in state.items():             # consumer: read everything that arrived
            x, actual = st["rb"].read(st["cursor"], st["rb"].end - st["cursor"])
            st["dropped"] += actual - st["cursor"]
            st["cursor"] = actual + x.shape[0]
            if keep_audio_s and st["kept"] < keep_audio_s * SR:   # bounded: isolation analysis only
                st["keep"].append(x)
                st["kept"] += x.shape[0]
        rss.append((time.monotonic() - t0, rss_mb()))
        time.sleep(0.2 if seconds < 60 else 1.0)
    for src in sources:
        src.stop()
    for src in sources:
        st = state[src.stream_id]
        wall = (st["last_arrival"] - st["first_arrival"]) / 1e9 if st["blocks"] > 1 else 0
        audio = st["samples"] / SR
        rate_audio = (st["samples"] - src.block_samples) / SR    # audio that arrived after block 1
        warm = [r for t, r in rss if t > min(30, seconds / 4)]
        res["streams"][src.stream_id] = {
            "label": src.label, "blocks": st["blocks"], "audio_s": round(audio, 2),
            "wall_s": round(wall, 2), "dropped_samples": st["dropped"],
            "rate_error_ppm": round((rate_audio / wall - 1) * 1e6, 1) if wall > 0 else None,
            "reanchors": st["tl"].reanchors, "gaps": st["tl"].gaps,
            "max_clock_residual_ms": round(st["tl"].max_abs_residual_s * 1000, 2),
            "max_pacing_lag_ms": round(getattr(src, "max_pacing_lag_s", 0.0) * 1000, 2),
            "paced": getattr(src, "pace", 0) > 0,
            "states": st["states"][:20],
        }
        state[src.stream_id]["audio"] = np.concatenate(st["keep"]) if st["keep"] else np.zeros(0)
    res["rss_mb_start"] = round(warm[0], 1) if warm else None
    res["rss_mb_end"] = round(warm[-1], 1) if warm else None
    res["rss_growth_mb"] = round(warm[-1] - warm[0], 2) if len(warm) > 1 else 0.0
    res["_audio"] = {sid: st["audio"] for sid, st in state.items()}
    return res


def decode(path: str) -> np.ndarray:
    out = subprocess.run([__import__("lcf.platform", fromlist=["x"]).ffmpeg(), "-nostdin", "-loglevel", "error", "-i", path, "-ac", "1", "-ar",
                          "16000", "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype="<f4").copy()


def leak_score(captured: np.ndarray, probe: np.ndarray) -> float:
    """Max normalised cross-correlation of `probe` inside `captured` (1.0 = perfectly present)."""
    if captured.size < probe.size or probe.size == 0:
        return 0.0
    n = 1 << int(np.ceil(np.log2(captured.size + probe.size)))
    corr = np.fft.irfft(np.fft.rfft(captured, n) * np.conj(np.fft.rfft(probe, n)), n)[:captured.size - probe.size + 1]
    # local energy of captured under the sliding window
    c2 = np.concatenate([[0.0], np.cumsum(captured.astype(np.float64) ** 2)])
    win = np.sqrt(np.maximum(c2[probe.size:] - c2[:-probe.size], 1e-12))
    return float(np.max(np.abs(corr) / (win * np.linalg.norm(probe) + 1e-12)))


class _SinkMonitor:
    """Records everything played into a sink (used only as the isolation test's control)."""

    def __new__(cls, sink: str):
        from lcf.sources.base import SubprocessPCMSource
        from lcf.sources.pipewire_app import pw_record_cmd

        class Mon(SubprocessPCMSource):
            def command(self) -> list[str]:
                return pw_record_cmd(sink, extra_props="stream.capture.sink = true")
        return Mon(stream_id="monitor", channel="remote", label=f"monitor: {sink}")


def _chime_energy(resid: np.ndarray, chime: np.ndarray) -> float:
    """Energy of the best-matching chime-shaped component in resid, relative to the chime itself."""
    if resid.size < chime.size:
        return 0.0
    n = 1 << int(np.ceil(np.log2(resid.size + chime.size)))
    corr = np.fft.irfft(np.fft.rfft(resid, n) * np.conj(np.fft.rfft(chime, n)), n)[:resid.size - chime.size + 1]
    gain = float(np.max(np.abs(corr)) / max(np.dot(chime, chime), 1e-12))
    return gain


def subtract_reference(cap: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, float]:
    """Align `ref` (the file app A played) with `cap`, subtract it with a least-squares gain.
    Returns (residual, normalised match score of the aligned reference)."""
    probe = ref[SR * 2:SR * 5] if ref.size > SR * 5 else ref
    n = 1 << int(np.ceil(np.log2(cap.size + probe.size)))
    corr = np.fft.irfft(np.fft.rfft(cap, n) * np.conj(np.fft.rfft(probe, n)), n)[:max(cap.size - probe.size + 1, 1)]
    pos = int(np.argmax(np.abs(corr)))            # cap[pos] corresponds to ref[2 s]
    lag = (SR * 2 if ref.size > SR * 5 else 0) - pos   # ref index = cap index + lag
    seg = np.zeros_like(cap)
    lo, hi = max(0, -lag), min(cap.size, ref.size - lag)
    if hi > lo:
        seg[lo:hi] = ref[lo + lag:hi + lag]
    g = float(np.dot(seg, cap) / max(np.dot(seg, seg), 1e-12))
    resid = cap - g * seg
    score = float(abs(np.dot(seg, cap)) / (np.linalg.norm(seg) * np.linalg.norm(cap) + 1e-12))
    return resid, score


def isolation_test(settings, seconds: float, speech_file: str, chime_file: str) -> dict:
    """Plays `speech_file` (app A) and repeated `chime_file` (app B) into a temporary *null sink*
    (inaudible), captures only app A, and checks the chime does not appear in the capture."""
    from lcf.sources.pipewire_app import PipeWireAppSource

    before = subprocess.run(["pactl", "get-default-sink"], capture_output=True, text=True).stdout.strip()
    mod = subprocess.run(["pactl", "load-module", "module-null-sink", "sink_name=lcf_gate1",
                          "sink_properties=device.description=lcf-gate1-test"],
                         capture_output=True, text=True, check=True).stdout.strip()
    procs: list[subprocess.Popen] = []
    stop = threading.Event()
    try:
        time.sleep(0.5)
        # never let the test sink become the user's default output
        if before and subprocess.run(["pactl", "get-default-sink"], capture_output=True,
                                     text=True).stdout.strip() != before:
            subprocess.run(["pactl", "set-default-sink", before])
        app_a = subprocess.Popen(["pw-play", "--target", "lcf_gate1", "-P",
                                  "{ application.name = lcf-gate1-speech }", speech_file],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        procs.append(app_a)

        def chimes():
            while not stop.wait(1.5):
                p = subprocess.Popen(["pw-play", "--target", "lcf_gate1", "-P",
                                      "{ application.name = lcf-gate1-chime }", chime_file],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                procs.append(p)
        th = threading.Thread(target=chimes, daemon=True)
        th.start()
        time.sleep(1.0)
        src = PipeWireAppSource("lcf-gate1-speech", stream_id="isolation")
        mon = _SinkMonitor("lcf_gate1")               # positive control: the full mix
        r = run_ingest([src, mon], seconds, settings, keep_audio_s=seconds)
        chime = decode(chime_file)[:SR]
        speech = decode(speech_file)
        out = {}
        for sid in ("isolation", "monitor"):
            cap = r["_audio"][sid]
            resid, present = subtract_reference(cap, speech)
            out[sid] = {"captured_s": round(cap.size / SR, 2), "speech_match": round(present, 4),
                        "chime_score": round(leak_score(resid, chime), 4),
                        "chime_energy_ratio": round(_chime_energy(resid, chime), 4)}
        return {"app_capture": out["isolation"], "mix_control": out["monitor"],
                "chime_leak_score": out["isolation"]["chime_score"],
                "control_chime_score": out["monitor"]["chime_score"],
                "speech_present_score": out["isolation"]["speech_match"],
                "capture": r["streams"]["isolation"]}
    finally:
        stop.set()
        for p in procs:
            if p.poll() is None:
                p.terminate()
        subprocess.run(["pactl", "unload-module", mod], capture_output=True)
        if before:
            subprocess.run(["pactl", "set-default-sink", before], capture_output=True)


def gate1_verdict(res: dict, iso: dict | None, seconds: float) -> list[tuple[str, str, bool]]:
    rows = []
    for sid, s in res["streams"].items():
        exp = seconds * 0.95
        rows.append((f"[{sid}] no lost audio", f"{s['dropped_samples']} dropped samples, "
                     f"{s['audio_s']:.1f}s audio in {s['wall_s']:.1f}s", s["dropped_samples"] == 0 and s["audio_s"] >= exp))
        if s.get("paced"):
            rows.append((f"[{sid}] replay timing", f"worst block late by {s['max_pacing_lag_ms']:.1f} ms;"
                         f" rate error {s['rate_error_ppm']} ppm",
                         s["max_pacing_lag_ms"] < 50 and abs(s["rate_error_ppm"] or 0) < 5 / 60 * 1000))
        rows.append((f"[{sid}] clock stable", f"re-anchors {s['reanchors']}, gaps {s['gaps']}, residual "
                     f"{s['max_clock_residual_ms']} ms", s["max_clock_residual_ms"] <= 20 and s["gaps"] == 0))
    rows.append(("memory flat", f"RSS {res['rss_mb_start']} -> {res['rss_mb_end']} MB "
                 f"({res['rss_growth_mb']:+.1f} MB)", abs(res["rss_growth_mb"]) < 20))
    if iso is not None:
        app, ctl = iso["app_capture"], iso["mix_control"]
        rows.append(("only the chosen app",
                     f"chime found in app capture: score {app['chime_score']:.2f}, level x{app['chime_energy_ratio']:.3f}"
                     f"; in full mix (control): score {ctl['chime_score']:.2f}, level x{ctl['chime_energy_ratio']:.3f}"
                     f"; speech match {app['speech_match']:.3f}",
                     ctl["chime_score"] > 0.5 and app["chime_score"] < 0.5 * ctl["chime_score"]
                     and app["chime_energy_ratio"] < 0.1 * max(ctl["chime_energy_ratio"], 1e-6)
                     and app["speech_match"] > 0.9))
    return rows


# ---------------------------------------------------------------------------------------------
# Gate 2
# ---------------------------------------------------------------------------------------------
def run_engine_on_file(settings, path: str, log_path: str, speed: float, start: float | None,
                       duration: float | None, console: bool = False) -> tuple[list, dict]:
    from lcf.engine import Engine
    from lcf.sinks.jsonl import JsonlSink
    from lcf.sources.replay import FileReplaySource

    sinks: list = [JsonlSink(log_path)]
    if console:
        from lcf.cli.engine import PlainPrinter
        sinks.append(PlainPrinter())
    eng = Engine(settings, [FileReplaySource(path, speed=speed, start_s=start, duration_s=duration)], sinks)
    eng.run()
    info = {"errors": eng.errors, "peak_vram_mb": eng.monitor.peak_vram_mb,
            "peak_rss_mb": round(eng.monitor.peak_rss_mb, 1)}
    if any(st.diar is not None for st in eng.streams.values()):
        d = next(st.diar for st in eng.streams.values() if st.diar is not None)
        info["diar_step_ms_p50"] = round(float(np.median(d.step_ms)), 1) if d.step_ms else None
        info["diar_step_ms_p95"] = round(float(np.percentile(d.step_ms, 95)), 1) if d.step_ms else None
        info["diar_steps"] = len(d.step_ms)
    st = next(iter(eng.streams.values()), None)
    if st is not None and st.diar is not None:
        info["g2b"] = g2b_info(eng, st)
    return M.load_events(log_path), info


def g2b_info(eng, st) -> dict:
    """Milestone G2b numbers for one stream: pause gating, skipped-audio overlaps, lag, backlog,
    the adaptive wait and the watchdog."""
    out: dict = {"gate_on": st.dgate is not None, "adaptive_on": eng.adaptive_on, "pins": eng.pins,
                 "diar_threads": eng.s.diar.num_threads,
                 "allow_spinning": getattr(st.diar, "allow_spinning", None),
                 "diar_provider": getattr(st.diar, "provider_in_use", None),
                 "audio_s": round(st.ring.end / SR, 2)}
    if st.dgate is not None:
        g = st.dgate
        out.update(skipped_s=round(g.skipped_samples / SR, 2), skip_runs=g.n_skip_runs,
                   steps_skipped=g.skipped_samples // (eng.s.diar.chunk_len * 1280),
                   skips=[(round(a, 3), round(b, 3)) for a, b in st.diar_skips])
    # round 2: safeguard skip-aheads, diarizer-caused drops, power-source switches, session swaps
    out.update(safeguard_on=getattr(eng, "safeguard_on", None),
               jumps=[(round(a, 3), round(b, 3)) for a, b in getattr(st, "diar_jumps", [])],
               jumped_s=round(sum(b - a for a, b in getattr(st, "diar_jumps", [])), 2),
               diar_dropped_blocks=getattr(st, "diar_dropped", 0) // 320,
               power_events=list(getattr(eng, "power_events", [])),
               diar_switches=list(getattr(st.diar, "switches", [])),
               withdrawals=getattr(eng.speakers, "n_withdrawals", 0) if eng.speakers is not None else None,
               recoveries=list(getattr(st, "recoveries", [])),
               degraded_at_end=getattr(st, "last_jump", None) is not None and not getattr(st, "recovered", False))
    fs = eng.fusion.streams.get(st.source.stream_id)
    if fs is not None:
        out["words_unknown"] = getattr(fs, "n_unknown", 0)
        out.update(words_overlapping_diar_skip=fs.n_skip_overlap,
                   word_ms_overlapping_diar_skip=round(fs.skip_overlap_s * 1000, 1),
                   guesses_caused_by_diar_skip=fs.n_skip_guesses, max_wait_final_ms=fs.max_wait_ms)
    p = st.pacing
    if p is not None:
        stale, lag, bl = list(p["stale"]), list(p["lag"]), list(p["backlog"])
        out["lag_ms"] = M._summary([x * 1000 for x in lag])
        out["staleness_ms"] = M._summary([x * 1000 for x in stale])
        out["backlog_ms"] = M._summary([b for _, b in bl])
        start = eng.s.fusion.max_wait_ms
        changes = list(p["max_wait"])
        out["max_wait_ms_series"] = [(0.0, start)] + changes

        def mw(t):
            v = start
            for tc, val in changes:
                if tc <= t:
                    v = val
            return v
        runs, cur = [], None
        for t, b in bl:
            if b > mw(t):
                cur = [t, t] if cur is None else [cur[0], t]
            elif cur is not None:
                runs.append(cur)
                cur = None
        if cur is not None:
            runs.append(cur)
        out["above_max_wait"] = {"periods": len(runs), "total_s": round(sum(b - a + 1 for a, b in runs), 1),
                                 "longest_s": round(max([b - a + 1 for a, b in runs] or [0]), 1)}
        if bl:
            t_end = bl[-1][0]
            last = [(t, b) for t, b in bl if t >= t_end - 300]
            from lcf.fusion.pacing import BacklogWatchdog
            out["backlog_slope_last5min_ms_per_s"] = round(BacklogWatchdog.slope(last), 3)
        out["backlog_warnings"] = list(p["warnings"])
        out["backlog_series"] = bl                  # (session s, ms) once a second: to judge warnings
    return out


def score_clip(events: list, rttm: str, start: float | None) -> dict:
    turns = M.read_rttm(rttm)
    t0 = M.audio_t0(events)
    off = start or 0.0
    to_file = lambda t: t - t0 + off      # noqa: E731
    to_sess = lambda t: t - off + t0      # noqa: E731
    words = M.final_words(events)
    if words:
        lo, hi = to_file(words[0].t0) - 5, to_file(words[-1].t1) + 5
        turns_in = [t for t in turns if t.t1 > lo and t.t0 < hi]
    else:
        turns_in = turns
    st = M.status_summary(events)
    last = [e.detail for e in events if isinstance(e, Status) and "guessed" in e.detail]
    guessed = int(last[-1]["guessed"]) if last else 0
    return {"words": len(words), "guessed_words": guessed,
            "guessed_share": round(guessed / max(len(words), 1), 4), "attribution": M.attribution(words, turns, to_file),
            "attribution_blocks": M.attribution_blocks(words, turns, to_file),
            "ttft_s": M.ttft(events, [t for t in turns_in if t.t0 >= off + 1.0], to_sess),
            "feedback_s": M.feedback_latency(events, [t for t in turns_in if t.t0 >= off + 1.0], to_sess),
            "commit_latency_s": M.commit_latency(words), **st}


def gate2_verdict(clip: dict, silence_words: int | None, info: dict) -> list[tuple[str, str, bool]]:
    rows = []
    fb = clip.get("feedback_s", {})
    rows.append(("first caption feedback (marker or text) p95 <= 0.5 s",
                 f"p50 {fb.get('p50')} s, p95 {fb.get('p95')} s over {fb.get('n')} onsets "
                 f"({fb.get('marker_already_showing', 0)} already showing, "
                 f"{fb.get('onsets_without_feedback', 0)} none)",
                 fb.get("n", 0) > 0 and fb["p95"] <= 0.5))
    tt = clip["ttft_s"]
    rows.append(("first words (tentative text) — info",
                 f"p50 {tt.get('p50')} s, p95 {tt.get('p95')} s over {tt.get('n')} onsets", None))
    cl = clip["commit_latency_s"]["from_word_end"]
    rows.append(("speaker-labelled line p95 <= 1.8 s (after word ends)",
                 f"p50 {cl.get('p50')} s, p95 {cl.get('p95')} s over {cl.get('n')} words",
                 cl.get("n", 0) > 0 and cl["p95"] <= 1.8))
    if silence_words is not None:
        rows.append(("silence + music: 0 words", f"{silence_words} words", silence_words == 0))
    a = clip["attribution"]
    rows.append(("word-speaker accuracy >= 85%", f"{a['accuracy'] * 100:.1f}% of {a['words_scored']} words "
                 f"(map {a['mapping']})", a["accuracy"] >= 0.85))
    lag = clip["lag_ms"]
    rows.append(("engine lag < 300 ms", f"p95 {lag.get('p95')} ms, max {lag.get('max')} ms",
                 lag.get("n", 0) > 0 and lag["p95"] < 300))
    vram = max(info.get("peak_vram_mb", 0), clip.get("peak_vram_mb", 0))
    rows.append(("peak GPU memory <= 4200 MB", f"{vram:.0f} MB", vram <= 4200))
    return rows
