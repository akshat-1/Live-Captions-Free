// Connection to lcf-daemon's /events endpoint with automatic reconnect and request/reply.
// Shared by the Firefox background page and the Chrome offscreen document.
class DaemonLink {
  constructor(url, onEvent, onState) {
    this.url = url; this.onEvent = onEvent; this.onState = onState || (() => {});
    this.ws = null; this.ok = false; this.nextId = 1; this.waiting = new Map(); this.feeds = [];
    this.connect();
  }
  connect() {
    let ws;
    try { ws = new WebSocket(this.url); } catch (e) { return this.retry(); }
    this.ws = ws;
    ws.onopen = () => { this.ok = true; this.onState(true); };
    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ok = false; this.onState(false);
      for (const [, r] of this.waiting) r.reject(new Error("lcf-daemon disconnected"));
      this.waiting.clear();
      this.retry();
    };
    ws.onerror = () => {};
    ws.onmessage = (m) => {
      let ev; try { ev = JSON.parse(m.data); } catch (e) { return; }
      if (ev.type === "reply") {
        const r = this.waiting.get(ev.id);
        if (r) { this.waiting.delete(ev.id); ev.ok ? r.resolve(ev.result) : r.reject(new Error(ev.error)); }
        return;
      }
      if (ev.type === "feeds") this.feeds = ev.feeds || [];
      this.onEvent(ev);
    };
  }
  retry() { setTimeout(() => this.connect(), 2000); }
  request(op, timeoutMs = 15000) {
    if (!this.ok) return Promise.reject(new Error("lcf-daemon is not running (start it with: lcf-daemon)"));
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.waiting.set(id, { resolve, reject });
      setTimeout(() => { if (this.waiting.delete(id)) reject(new Error("lcf-daemon did not answer")); }, timeoutMs);
      this.ws.send(JSON.stringify({ ...op, id }));
    });
  }
}
// streams whose captions belong in a tab: its own feed plus the microphone ("You")
function eventStream(ev) { return ev.stream_id || (ev.detail && ev.detail.stream) || null; }
