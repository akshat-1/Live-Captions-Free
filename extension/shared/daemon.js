// Connection to lcf-daemon's /events endpoint: finds the daemon (it prefers port 8765 but moves to
// the next free port up to 8784 when another program holds it), reconnects, request/reply.
// Shared by the Firefox background page and the Chrome offscreen document.
const LCF_PORTS = Array.from({ length: 20 }, (_, i) => 8765 + i);

class DaemonLink {
  constructor(onEvent, onState) {
    this.onEvent = onEvent; this.onState = onState || (() => {});
    this.ws = null; this.ok = false; this.nextId = 1; this.waiting = new Map(); this.feeds = [];
    this.port = LCF_PORTS[0]; this.tryIdx = 0;
    this.connect();
  }
  get url() { return `ws://127.0.0.1:${this.port}/events`; }
  connect() {
    let ws;
    try { ws = new WebSocket(this.url); } catch (e) { return this.next(); }
    this.ws = ws;
    let hello = false;
    ws.onclose = () => {
      if (this.ws !== ws) return;
      if (hello) {
        this.ok = false; this.onState(false);
        for (const [, r] of this.waiting) r.reject(new Error("lcf-daemon disconnected"));
        this.waiting.clear();
        this.tryIdx = 0;
        setTimeout(() => this.connect(), 1500);      // same port first: it usually comes back
      } else {
        this.next();
      }
    };
    ws.onerror = () => {};
    ws.onmessage = (m) => {
      let ev; try { ev = JSON.parse(m.data); } catch (e) { ev = null; }
      if (!hello) {                                    // something else on this port: move on
        if (ev && ev.type === "hello" && ev.schema === "lcf.v1") {
          hello = true; this.ok = true; this.tryIdx = 0; this.onState(true);
        } else { ws.close(); }
        return;
      }
      if (!ev) return;
      if (ev.type === "reply") {
        const r = this.waiting.get(ev.id);
        if (r) { this.waiting.delete(ev.id); ev.ok ? r.resolve(ev.result) : r.reject(new Error(ev.error)); }
        return;
      }
      if (ev.type === "feeds") this.feeds = ev.feeds || [];
      this.onEvent(ev);
    };
  }
  next() {                                             // try the next port; pause after a full sweep
    this.tryIdx += 1;
    const wrapped = this.tryIdx % LCF_PORTS.length === 0;
    this.port = LCF_PORTS[this.tryIdx % LCF_PORTS.length];
    setTimeout(() => this.connect(), wrapped ? 3000 : 50);
  }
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
