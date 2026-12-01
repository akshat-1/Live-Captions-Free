# ADR 0002 — Live feeds, overlay and saved sessions (Milestone 3)

Status: accepted (2026-12-01) · Plan: `docs/plan-m3.md`

## Decisions
1. **Daemon + clients.** `lcf-daemon` owns the models and the engine; the overlay, the browser
   extension and `lcf-ctl` are separate processes speaking JSON over `ws://127.0.0.1:8765`
   (`/events`: lcf.v1 events out, control ops in; `/ingest`: browser audio in). A slow or
   restarted client can't stall the engine and vice versa. Each client queue is bounded (500
   events; tentative/status/activity dropped first).
2. **Security.** Bind 127.0.0.1 only; accept connections only with no `Origin` (local programs) or
   an extension origin (`moz-extension://*`, `chrome-extension://*`); reject non-localhost `Host`
   headers (DNS rebinding). A web page therefore cannot read captions or inject audio.
3. **Hot-switching.** `Engine(persistent=True)` attaches/detaches/pauses feeds while running.
   Models are never reloaded; a detached feed hands its diarizer to the next feed immediately
   (its last second of words keeps the speakers already seen). Measured: 0.2 s for the first
   switch, ~12 ms after; one diarizer for the whole session (no second GPU worker).
4. **Overlay.** PySide6 on the system Python (already installed; nothing added). On KDE/wlroots
   Wayland: layer-shell *overlay* layer via KDE's LayerShellQt called with `ctypes` (no bindings
   exist) → above fullscreen windows, click-through (`WindowTransparentForInput`), no focus.
   Elsewhere: frameless always-on-top window. The bar is a single top-level `QLabel` whose
   background is painted by hand (stylesheet rgba backgrounds render too faint under KWin blur).
5. **Global keys.** On Wayland apps cannot grab keys; `lcf-ctl install-shortcuts` writes
   `.desktop` files with `X-KDE-Shortcuts` that kglobalaccel registers (verified), running
   `lcf-ctl overlay toggle` etc.
6. **Browser.** Firefox has no `tabCapture`, but each Firefox tab gets its own PipeWire stream
   named after the page title (at stream creation). The Firefox extension asks the daemon to
   capture that stream (title match → the browser's only running stream → otherwise refuse and
   list candidates). Chrome uses `tabCapture` + offscreen document, plays the audio back, and
   streams 16 kHz float32. Both inject an in-page caption box that follows the fullscreen
   element (a fullscreen bare `<video>` can't hold children: the desktop overlay covers it).
7. **Sessions.** SQLite (`~/.local/share/lcf/sessions.db`, WAL) written by a background thread in
   batches: `sessions`, `feeds`, `segments` (upsert on Commit, update on Relabel). Exports:
   Markdown (speaker paragraphs), SRT, VTT (`<v Speaker>` tags), optionally one feed with times
   relative to when it was attached.

## Consequences / risks
* Firefox tab matching relies on PipeWire stream names; several silent/unnamed streams from one
  browser → the user picks from the overlay's list.
* The extension is unsigned: Firefox loads it as a temporary add-on (or LibreWolf with signing
  off) until it is signed via addons.mozilla.org (self-distribution, no listing needed).
* Speaker labels restart per feed (a new feed is new people); names come in Milestone 4.
