// Chrome background service worker (Manifest V3). Audio capture and the daemon connections live
// in an offscreen document (service workers can't hold media streams); this worker starts it,
// keeps per-tab state in storage.session (the worker may be suspended) and relays captions into
// the page.
const OFFSCREEN = "offscreen.html";

async function ensureOffscreen() {
  const has = await chrome.runtime.getContexts({ contextTypes: ["OFFSCREEN_DOCUMENT"] });
  if (has.length) return;
  await chrome.offscreen.createDocument({ url: OFFSCREEN, reasons: ["USER_MEDIA"],
    justification: "Capture this tab's audio for local live captions" });
}
const getState = async () => (await chrome.storage.session.get("st")).st || { tabId: null, inpage: true, streamId: null };
const setState = (st) => chrome.storage.session.set({ st });
const toOffscreen = (msg) => chrome.runtime.sendMessage({ target: "offscreen", ...msg });

async function inject(tabId) {
  await chrome.scripting.executeScript({ target: { tabId }, files: ["captions.js"] }).catch(() => {});
}

async function stateFor(tabId, error) {
  const st = await getState();
  let info = { daemon: false, feed: "" };
  try { info = await toOffscreen({ cmd: "info" }) || info; } catch (e) { /* not started yet */ }
  return { mode: "chrome", daemon: info.daemon, feed: info.feed, capturing: st.tabId === tabId,
           inpage: st.tabId === tabId ? st.inpage : true, error };
}

async function start(m) {
  await ensureOffscreen();
  const st = await getState();
  if (st.tabId != null && st.tabId !== m.tabId) chrome.tabs.sendMessage(st.tabId, { lcf: "stop" }).catch(() => {});
  const streamId = await chrome.tabCapture.getMediaStreamId({ targetTabId: m.tabId });
  const r = await toOffscreen({ cmd: "start", streamId, label: m.title || m.url || "browser tab" });
  if (!r || r.error) throw new Error(r ? r.error : "capture failed");
  await setState({ tabId: m.tabId, inpage: m.inpage !== false, streamId: r.stream_id });
  if (m.inpage !== false) await inject(m.tabId);
}

async function stop(tabId) {
  const st = await getState();
  if (st.tabId == null) return;
  chrome.tabs.sendMessage(st.tabId, { lcf: "stop" }).catch(() => {});
  await toOffscreen({ cmd: "stop" }).catch(() => {});
  await setState({ tabId: null, inpage: true, streamId: null });
}

chrome.runtime.onMessage.addListener((m, sender, reply) => {
  if (m.target === "bg-event") {           // caption event from the offscreen document
    getState().then((st) => {
      if (st.tabId != null && st.inpage) chrome.tabs.sendMessage(st.tabId, { lcf: "event", ev: m.ev }).catch(() => {});
      if (m.ev.type === "feeds" && st.streamId && !m.ev.feeds.some((f) => f.stream_id === st.streamId)
          && m.ev.feeds.length) {            // switched to another feed elsewhere
        stop(st.tabId);
      }
    });
    return false;
  }
  if (m.target === "offscreen") return false;
  (async () => {
    try {
      if (m.cmd === "start") await start(m);
      else if (m.cmd === "stop") await stop(m.tabId);
      else if (m.cmd === "inpage") {
        const st = await getState();
        if (st.tabId === m.tabId) {
          st.inpage = m.on; await setState(st);
          if (m.on) await inject(m.tabId); else chrome.tabs.sendMessage(m.tabId, { lcf: "stop" }).catch(() => {});
        }
      }
      reply(await stateFor(m.tabId));
    } catch (e) {
      reply(await stateFor(m.tabId, String(e.message || e)));
    }
  })();
  return true;                               // async reply
});

chrome.tabs.onRemoved.addListener(async (tabId) => { if ((await getState()).tabId === tabId) stop(tabId); });
chrome.tabs.onUpdated.addListener(async (tabId, info) => {
  const st = await getState();
  if (st.tabId === tabId && st.inpage && info.status === "complete") inject(tabId);
});
