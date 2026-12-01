// Firefox / FireDragon / LibreWolf background page (Manifest V2, persistent).
// Firefox has no tabCapture, but it gives every tab its own PipeWire audio stream named after the
// tab title, so "caption this tab" asks lcf-daemon to capture that stream (no audio passes
// through the browser). Captions are relayed into the page by the content script.
const PORT = 8765;
const tabs = new Map();          // tabId -> {streamId, inpage}
let browserName = "firefox";
browser.runtime.getBrowserInfo().then((i) => { browserName = i.name || "firefox"; });

const link = new DaemonLink(`ws://127.0.0.1:${PORT}/events`, onEvent, () => {});

function localStreams() { return new Set(link.feeds.filter((f) => f.local).map((f) => f.stream_id)); }

function onEvent(ev) {
  if (ev.type === "feeds") {         // our feed was switched away elsewhere (overlay, lcf-ctl)
    const live = new Set(ev.feeds.map((f) => f.stream_id));
    for (const [tabId, t] of tabs) if (t.streamId && !live.has(t.streamId)) stopTab(tabId, false);
  }
  const sid = eventStream(ev), mics = localStreams();
  for (const [tabId, t] of tabs) {
    if (!t.inpage) continue;
    if (!sid || sid === t.streamId || mics.has(sid) || ev.type === "feeds") {
      browser.tabs.sendMessage(tabId, { lcf: "event", ev }).catch(() => {});
    }
  }
}

async function inject(tabId) {
  await browser.tabs.executeScript(tabId, { file: "captions.js" }).catch(() => {});
}

async function stopTab(tabId, detach = true) {
  const t = tabs.get(tabId);
  if (!t) return;
  tabs.delete(tabId);
  browser.tabs.sendMessage(tabId, { lcf: "stop" }).catch(() => {});
  if (detach && t.streamId) await link.request({ op: "detach", stream_id: t.streamId }).catch(() => {});
}

function stateOf(tabId, error) {
  const t = tabs.get(tabId);
  const feed = link.feeds.filter((f) => !f.local).map((f) => f.label.replace(/^\w+: /, "")).join(", ");
  return { mode: "firefox", daemon: link.ok, capturing: !!t, inpage: t ? t.inpage : true, feed, error };
}

browser.runtime.onMessage.addListener(async (m) => {
  if (m.cmd === "state") return stateOf(m.tabId);
  if (m.cmd === "start") {
    try {
      for (const id of [...tabs.keys()]) await stopTab(id, false);   // the daemon switches feeds
      const r = await link.request({ op: "attach", kind: "tab", title: m.title || "", browser: browserName });
      tabs.set(m.tabId, { streamId: r.stream_id, inpage: m.inpage !== false });
      if (m.inpage !== false) await inject(m.tabId);
      return stateOf(m.tabId);
    } catch (e) {
      return stateOf(m.tabId, String(e.message || e));
    }
  }
  if (m.cmd === "stop") { await stopTab(m.tabId); return stateOf(m.tabId); }
  if (m.cmd === "inpage") {
    const t = tabs.get(m.tabId);
    if (t) {
      t.inpage = m.on;
      if (m.on) await inject(m.tabId); else browser.tabs.sendMessage(m.tabId, { lcf: "stop" }).catch(() => {});
    }
    return stateOf(m.tabId);
  }
});

browser.tabs.onRemoved.addListener((tabId) => stopTab(tabId));
browser.tabs.onUpdated.addListener((tabId, info) => {   // page navigated: re-add in-page captions
  const t = tabs.get(tabId);
  if (t && t.inpage && info.status === "complete") inject(tabId);
});
