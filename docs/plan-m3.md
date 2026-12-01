# Milestone 3 plan — live feeds, floating captions, saved sessions

Status: in progress (2026-12-01). Builds on Milestones 1–2 (engine passes Gates 1 and 2).

## What Milestone 3 adds, in one paragraph
Today the engine is a terminal program: you start it on one feed and it prints captions. After this
milestone it runs as a **background service** that keeps the models loaded, a **floating caption bar**
shows captions on top of everything (even fullscreen video) without stealing clicks, a **browser
extension** attaches the current tab with one click and can also draw captions *inside* the video
player, you can **switch feeds** (tab → Zoom → a file) without restarting, and every session is
**saved** and can be exported as Markdown, `.srt` or `.vtt`.

## Gate 3 (from the spec) and how each part is checked
| Requirement | How we check it | Pass |
|---|---|---|
| Live 20-min test on a browser video | `lcf-bench live` records VRAM/RAM/lag every second while the extension streams a YouTube video | runs 20 min, no crash, lag p95 < 300 ms |
| Live test on a multi-speaker call | same, attached to a browser call or Zoom (needs you for the call) | captions + speaker pills work |
| Peak VRAM ≤ 4.2 GB | resource monitor (both processes) | ≤ 4,200 MB |
| Hot-switching between feeds | scripted: file → browser tab → app → file, 5 switches; measure switch time and that models are not reloaded | each switch < 1 s to "attached", no RAM growth |
| Readable over fullscreen video | screenshots of the native bar and the in-page captions over fullscreen YouTube | text visible, contrast OK |

## Main decisions (also recorded in `docs/adr/0002-live-feeds-overlay.md`)

### 1. Process layout
```
 Firefox / FireDragon tab ──(extension: "caption this tab")──┐
 Chrome tab ──(extension: tabCapture → PCM over WebSocket)───┤
 any app (PipeWire) / mic / URL / file ──────────────────────┤
                                                             ▼
                         lcf-daemon  (models loaded once; ws://127.0.0.1:8765)
                           ├─ feeds: attach / detach / pause, hot-switch
                           ├─ engine (VAD, ASR, diarizer worker, fusion)
                           ├─ SQLite session writer
                           └─ event broadcast (bounded per client)
                                │                      │
                    lcf-overlay (Qt, separate)    browser extension (in-page captions)
```
* The overlay and the extension are **separate processes** that only read events, so a slow or
  restarted engine can never freeze them, and they can never slow the engine.
* One local port, `127.0.0.1` only. Web pages cannot connect: the daemon only accepts connections
  whose browser `Origin` is one of our extensions (or none, for local programs).

### 2. Hot-switching without reloading models
* The engine gets `attach(source)` / `detach(stream_id)` / `pause()` / `resume()` while running.
* Models (speech, diarizer worker, VAD) are created once at start; a new feed only gets a fresh
  ring buffer, clock mapping and a *reset* diarizer state (the diarizer worker is reused).
* Switching: the old feed's open sentence is closed and committed, its line stays on screen, the
  new feed starts. Target < 1 s.

### 3. Floating caption bar (`lcf-overlay`)
* Qt 6 (PySide6, already installed system-wide) — runs on the **system Python**, not the engine
  venv, and needs nothing else installed.
* On KDE Wayland it uses the **layer-shell** protocol (KDE's LayerShellQt, already installed;
  called via `ctypes`) on the *overlay* layer: it stays above fullscreen windows, has no frame or
  taskbar entry, and is **click-through** (mouse passes to the video underneath).
  Tested on this laptop on 2026-12-01: renders over video, centred at the bottom.
* Other desktops / X11: a frameless always-on-top window (documented fallback).
* Looks: last 2 finished lines with a coloured speaker pill, the live (tentative) text in grey
  italics, a "● speaking…" marker, and a small status chip (feed name, paused, lag warning).
* Controls:
  * Tray icon menu: pick a feed (apps playing audio, connected browser tabs, URL, file), pause,
    show/hide, unlock to move, quit.
  * Global keyboard shortcuts through KDE (`lcf-ctl overlay toggle`, `lcf-ctl pause`,
    `lcf-ctl overlay unlock`): bound once in System Settings → Shortcuts (we provide a helper that
    registers them). On Wayland an app cannot grab keys itself; this is the supported way.
  * "Unlock" mode: the bar becomes draggable and resizable; "lock" makes it click-through again
    and remembers the position.

### 4. Browser extension (`extension/`)
* **Chrome**: Manifest V3, `tabCapture` + an offscreen document. The tab's audio is played back to
  you unchanged (re-routed to the speakers) and a copy is down-sampled to 16 kHz and sent to the
  daemon as binary audio frames.
* **Firefox / FireDragon / LibreWolf**: Firefox has no `tabCapture`. But Firefox already gives
  each tab its own PipeWire audio stream named after the tab title (seen in `lcf-capture --list`),
  so the extension sends "attach the stream whose title is *this tab's title*" and the daemon
  captures it via PipeWire (Mode B), exactly as the spec's Mode B. No audio passes through the
  browser.
* **In-page captions (both browsers)**: the content script draws the same caption box inside the
  page and moves it *into the fullscreen element* when a video goes fullscreen, so captions stay
  visible in fullscreen web video. Optional per tab (toggle in the popup).
* Popup: Start/Stop captions for this tab, "show captions in page" switch, daemon status.

### 5. Saved sessions
* `lcf/sinks/sqlite.py`: one SQLite file (`~/.local/share/lcf/sessions.db`), tables `sessions`
  (start, end, feeds), `segments` (one row per caption line; updated when the line grows or is
  relabelled), `feeds` (what was attached when). Written in batches by its own thread.
* `lcf-export <session> --format md|srt|vtt` and an "Export last session" item in the tray menu.
  Speaker tags are kept (`SPEAKER_01:` in SRT/VTT `<v>` voice tags; headings in Markdown).

### 6. Bounded everything
* Each WebSocket client has a send queue of 500 events; when full, tentative/status events are
  dropped first, then the oldest. Incoming browser audio uses the existing 30 s ring buffer.
* The daemon keeps no unbounded lists (fusion already caps its history).

## Order of work (vertical slices)
1. Engine: dynamic attach/detach/pause + diarizer reuse; tests. Hot-switch test on files.
2. Daemon + WebSocket protocol (events out, control in, browser audio in) + Origin check; tests.
3. SQLite writer + exporters; tests.
4. Overlay (layer-shell, click-through, tray, lock/unlock, reconnect); screenshot check.
5. `lcf-ctl` + KDE shortcut registration.
6. Browser extension (Firefox path first — your browsers — then Chrome); in-page captions.
7. Gate 3 runs: hot-switch script, 20-min browser video, fullscreen screenshots; call test with you.
8. Results in `docs/results.md`, stop for review before Milestone 4.

## Not in Milestone 3 (by the spec's order)
Click-to-name speakers and voice profiles, glossary, echo guard, transcript drawer (Milestone 4);
auto-docking the bar to a specific window (optional in the spec; the bar is positioned manually).
