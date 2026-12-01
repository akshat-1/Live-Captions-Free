// Popup: asks the background for this tab's state and sends start / stop / in-page commands.
const api = typeof browser !== "undefined" ? browser : chrome;
const $ = (id) => document.getElementById(id);
let tab = null, state = null;

const send = (msg) => new Promise((res) => api.runtime.sendMessage(msg, (r) => res(r || {})));
// Firefox returns a promise from sendMessage; normalise both styles
const ask = (msg) => (typeof browser !== "undefined") ? browser.runtime.sendMessage(msg) : send(msg);

function show(s) {
  state = s;
  $("daemon").textContent = s.daemon ? `Connected to lcf-daemon${s.feed ? " — captioning: " + s.feed : ""}`
    : "lcf-daemon is not running. Start it with:  lcf-daemon";
  $("daemon").className = s.daemon ? "muted" : "small err";
  const b = $("toggle");
  b.disabled = !s.daemon;
  b.textContent = s.capturing ? "Stop captions for this tab" : "Caption this tab";
  b.className = s.capturing ? "stop" : "";
  $("inpage").checked = s.inpage !== false;
  $("msg").textContent = s.error || (s.mode === "firefox" && !s.capturing
    ? "Audio is taken from this tab's own audio stream (PipeWire)." : "");
  $("msg").className = "small" + (s.error ? " err" : " muted");
}

async function refresh() { show(await ask({ cmd: "state", tabId: tab.id })); }

$("toggle").onclick = async () => {
  $("toggle").disabled = true;
  show(await ask({ cmd: state.capturing ? "stop" : "start", tabId: tab.id, title: tab.title,
                   url: tab.url, inpage: $("inpage").checked }));
};
$("inpage").onchange = async () => show(await ask({ cmd: "inpage", tabId: tab.id, on: $("inpage").checked }));

const activeTab = () => (typeof browser !== "undefined")
  ? browser.tabs.query({ active: true, currentWindow: true })
  : new Promise((res) => chrome.tabs.query({ active: true, currentWindow: true }, res));
activeTab().then(async (tabs) => { tab = tabs[0]; await refresh(); });
