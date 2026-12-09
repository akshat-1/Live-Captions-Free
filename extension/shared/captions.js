// In-page captions (content script). Draws the caption box inside the page and moves it into the
// fullscreen element when a video goes fullscreen, so captions stay visible in fullscreen web
// video. Receives daemon events relayed by the extension background:
//   {lcf: "event", ev}  {lcf: "stop"}
// Shadow DOM + pointer-events:none: the page's styles can't break it and it never blocks clicks.
(() => {
  if (window.__lcfCaptions) return;
  window.__lcfCaptions = true;
  const api = typeof browser !== "undefined" ? browser : chrome;

  const PALETTE = ["#3b82f6", "#f59e0b", "#a855f7", "#ef4444", "#14b8a6", "#ec4899", "#84cc16", "#f97316"];
  const color = (s) => s === "You" ? "#22c55e"
    : /^SPEAKER_\d+$/.test(s) ? PALETTE[(parseInt(s.slice(8), 10) - 1) % PALETTE.length]
    : PALETTE[[...s].reduce((a, c) => a + c.charCodeAt(0), 0) % PALETTE.length];
  const nice = (s) => /^SPEAKER_\d+$/.test(s) ? `Speaker ${parseInt(s.slice(8), 10)}`
    : s === "SPEAKER_??" ? "Speaker ?" : s;
  const MAX_LINES = 2, LINGER_MS = 8000, MAX_CHARS = 140;
  const clip = (t) => {
    if (t.length <= MAX_CHARS) return t;
    const cut = t.slice(-MAX_CHARS), i = cut.indexOf(" ");
    return "…" + (i >= 0 ? cut.slice(i + 1) : cut);
  };

  // ---- state (same rules as lcf/overlay/model.py) ----
  const segs = new Map();           // seg_id -> {speaker, text}
  const tent = new Map();           // stream_id -> text
  const speaking = new Map();       // stream_id -> bool
  const names = new Map();          // stream_id -> {SPEAKER_01: "Alex"} (named speakers)
  let lastActivity = Date.now();

  function onEvent(ev) {
    switch (ev.type) {
      case "commit":
        segs.delete(ev.seg_id);
        segs.set(ev.seg_id, { speaker: ev.speaker, text: ev.text, stream: ev.stream_id });
        while (segs.size > 12) segs.delete(segs.keys().next().value);
        lastActivity = Date.now();
        return true;
      case "relabel": {
        let hit = false;
        for (const id of ev.seg_ids || []) if (segs.has(id)) { segs.get(id).speaker = ev.new_speaker; hit = true; }
        return hit;
      }
      case "tentative":
        tent.set(ev.stream_id, ev.text || "");
        if (ev.text) lastActivity = Date.now();
        return true;
      case "activity":
        speaking.set(ev.stream_id, ev.state === "start");
        if (ev.state === "start") lastActivity = Date.now(); else tent.delete(ev.stream_id);
        return true;
      case "names": {
        const m = {};
        for (const [lab, n] of Object.entries(ev.names || {})) m[lab] = n.name;
        names.set(ev.stream_id, m);
        return true;
      }
      case "feeds": {
        const live = new Set((ev.feeds || []).map((f) => f.stream_id));
        for (const m of [tent, speaking]) for (const k of [...m.keys()]) if (!live.has(k)) m.delete(k);
        return true;
      }
    }
    return false;
  }

  // ---- DOM ----
  const host = document.createElement("div");
  host.setAttribute("data-lcf-captions", "");
  const root = host.attachShadow({ mode: "closed" });
  root.innerHTML = `<style>
    :host { all: initial; }
    .box { position: fixed; left: 50%; bottom: 9%; transform: translateX(-50%);
      width: min(80vw, 1100px); z-index: 2147483647; pointer-events: none;
      font: 500 clamp(16px, 2.2vw, 30px)/1.35 system-ui, "Noto Sans", sans-serif; color: #fff;
      background: rgba(12,12,14,.80); border-radius: 12px; padding: .4em .8em;
      text-shadow: 0 1px 2px rgba(0,0,0,.6); display: none; }
    .box.on { display: block; }
    .row { margin: .1em 0; }
    .pill { font-size: .62em; font-weight: 700; padding: .1em .45em; border-radius: .35em;
      margin-right: .5em; vertical-align: .15em; color: #fff; }
    .live { color: #c8c8c8; font-style: italic; }
    .spk { color: #9ca3af; }
  </style><div class="box" role="status" aria-live="polite"></div>`;
  const box = root.querySelector(".box");

  function place() {
    const fs = document.fullscreenElement || document.webkitFullscreenElement;
    // a fullscreen <video> element cannot hold children: then the desktop overlay covers it
    const parent = fs && fs.tagName !== "VIDEO" ? fs : document.documentElement;
    if (host.parentNode !== parent) parent.appendChild(host);
  }

  function render() {
    const rows = [];
    if (Date.now() - lastActivity <= LINGER_MS) {
      for (const s of [...segs.values()].slice(-MAX_LINES)) rows.push({ k: "line", ...s });
    }
    const liveStreams = new Set();
    for (const [sid, t] of tent) if (t) { rows.push({ k: "live", text: t }); liveStreams.add(sid); }
    for (const [sid, on] of speaking) if (on && !liveStreams.has(sid)) rows.push({ k: "spk" });
    box.replaceChildren(...rows.map((r) => {
      const d = document.createElement("div");
      d.className = "row";
      if (r.k === "line") {
        if (r.speaker === "SPEAKER_??") {        // not sure who spoke: no label at all
          d.append(document.createTextNode(clip(r.text)));
        } else {
          const p = document.createElement("span");
          const shown = (names.get(r.stream) || {})[r.speaker] || r.speaker;
          p.className = "pill"; p.style.background = color(r.speaker); p.textContent = nice(shown);
          d.append(p, document.createTextNode(clip(r.text)));
        }
      } else if (r.k === "live") {
        d.className = "row live"; d.textContent = clip(r.text);
      } else {
        d.className = "row spk"; d.textContent = "● speaking…";
      }
      return d;
    }));
    box.classList.toggle("on", rows.length > 0);
  }

  let pending = false;
  const schedule = () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => { pending = false; render(); });
  };

  function stop() {
    host.remove();
    api.runtime.onMessage.removeListener(onMsg);
    document.removeEventListener("fullscreenchange", place);
    clearInterval(timer);
    window.__lcfCaptions = false;
  }

  function onMsg(m) {
    if (!m || !m.lcf) return;
    if (m.lcf === "stop") return stop();
    if (m.lcf === "event" && onEvent(m.ev)) schedule();
  }

  place();
  document.addEventListener("fullscreenchange", place);
  document.addEventListener("webkitfullscreenchange", place);
  api.runtime.onMessage.addListener(onMsg);
  const timer = setInterval(render, 1000);       // let old lines fade out
})();
