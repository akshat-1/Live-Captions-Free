// Offscreen document: captures the tab, keeps it audible, streams 16 kHz mono float32 audio to
// lcf-daemon (/ingest) and relays caption events (/events) to the background worker.
let cap = null;   // {stream, playCtx, capCtx, ws, streamId}

const link = new DaemonLink(
  (ev) => chrome.runtime.sendMessage({ target: "bg-event", ev }).catch(() => {}), () => {});

async function startCapture(streamId, label) {
  await stopCapture();
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { mandatory: { chromeMediaSource: "tab", chromeMediaSourceId: streamId } }, video: false });
  // tabCapture mutes the tab; route the captured audio back to the speakers so the user still hears it
  const playCtx = new AudioContext();
  playCtx.createMediaStreamSource(stream).connect(playCtx.destination);
  // a second context at 16 kHz: the browser resamples for us
  const capCtx = new AudioContext({ sampleRate: 16000 });
  await capCtx.audioWorklet.addModule("pcm-worklet.js");
  const node = new AudioWorkletNode(capCtx, "pcm-tap", { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1] });
  capCtx.createMediaStreamSource(stream).connect(node);
  const mute = capCtx.createGain(); mute.gain.value = 0; node.connect(mute).connect(capCtx.destination);

  if (!link.ok) throw new Error("lcf-daemon is not running (start it with: lcf-daemon)");
  const ws = new WebSocket(`ws://127.0.0.1:${link.port}/ingest`);
  ws.binaryType = "arraybuffer";
  const attached = new Promise((resolve, reject) => {
    ws.onopen = () => ws.send(JSON.stringify({ label, sample_rate: 16000, format: "f32le" }));
    ws.onmessage = (m) => { try { const r = JSON.parse(m.data); if (r.type === "attached") resolve(r.stream_id); } catch (e) {} };
    ws.onerror = () => reject(new Error("lcf-daemon is not running (start it with: lcf-daemon)"));
    ws.onclose = (e) => reject(new Error(e.reason || "lcf-daemon closed the connection"));
  });
  // batch ~100 ms per message; drop audio if the socket backs up (bounded, never grows)
  let parts = [], n = 0;
  node.port.onmessage = (e) => {
    if (ws.readyState !== WebSocket.OPEN) return;
    parts.push(e.data); n += e.data.length;
    if (n >= 1600) {
      const out = new Float32Array(n); let o = 0;
      for (const p of parts) { out.set(p, o); o += p.length; }
      parts = []; n = 0;
      if (ws.bufferedAmount < 16000 * 4 * 2) ws.send(out.buffer);
    }
  };
  const sid = await attached;
  cap = { stream, playCtx, capCtx, ws, streamId: sid };
  stream.getAudioTracks()[0].onended = () => stopCapture();
  return sid;
}

async function stopCapture() {
  if (!cap) return;
  const c = cap; cap = null;
  try { c.ws.close(); } catch (e) {}
  c.stream.getTracks().forEach((t) => t.stop());
  await c.playCtx.close().catch(() => {}); await c.capCtx.close().catch(() => {});
}

chrome.runtime.onMessage.addListener((m, sender, reply) => {
  if (m.target !== "offscreen") return false;
  (async () => {
    if (m.cmd === "start") {
      try { reply({ stream_id: await startCapture(m.streamId, m.label) }); }
      catch (e) { await stopCapture(); reply({ error: String(e.message || e) }); }
    } else if (m.cmd === "stop") { await stopCapture(); reply({}); }
    else if (m.cmd === "info") {
      reply({ daemon: link.ok, feed: link.feeds.filter((f) => !f.local).map((f) => f.label.replace(/^\w+: /, "")).join(", ") });
    }
  })();
  return true;
});
