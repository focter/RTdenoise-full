/**
 * AudioWorklet processor — captures microphone PCM and sends to main thread.
 * Buffers 512 samples (~10.7ms at 48kHz) before posting, to reduce message overhead.
 */
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buf = [];
    this._sendSize = 512;
  }

  process(inputs) {
    const ch = inputs[0]?.[0];
    if (!ch) return true;

    for (let i = 0; i < ch.length; i++) {
      this._buf.push(ch[i]);
    }

    if (this._buf.length >= this._sendSize) {
      this.port.postMessage(
        new Float32Array(this._buf.splice(0, this._sendSize))
      );
    }

    return true; // keep processor alive
  }
}

registerProcessor('capture-processor', CaptureProcessor);
