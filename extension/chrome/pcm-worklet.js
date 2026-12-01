// AudioWorklet: mixes the input to mono and posts each 128-sample render quantum (16 kHz context).
class PcmTap extends AudioWorkletProcessor {
  process(inputs) {
    const ch = inputs[0];
    if (ch && ch.length) {
      const out = new Float32Array(ch[0].length);
      for (const c of ch) for (let i = 0; i < out.length; i++) out[i] += c[i] / ch.length;
      this.port.postMessage(out, [out.buffer]);
    }
    return true;
  }
}
registerProcessor("pcm-tap", PcmTap);
