const PRE_ROLL = 0.4;
const POST_ROLL = 0.3;

/** マイクを無加工で取り込み、32bit浮動小数のWAVにする。 */
export class Recorder {
  private chunks: Float32Array[] = [];
  private recording = false;
  private constructor(private context: AudioContext, private stream: MediaStream) {}

  static async open(deviceId: string, onLevel: (peak: number) => void): Promise<Recorder> {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { deviceId: deviceId ? { exact: deviceId } : undefined, channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const context = new AudioContext();
    await context.audioWorklet.addModule("/capture.js");
    const recorder = new Recorder(context, stream);
    const node = new AudioWorkletNode(context, "capture");
    let peak = 0;
    let count = 0;
    node.port.onmessage = ({ data }: MessageEvent<Float32Array>) => {
      // 録音前も直近0.4秒を持ち続け、押した直後に話し始めても文頭が欠けないようにする。
      recorder.chunks.push(data);
      if (!recorder.recording) while (recorder.chunks.length * data.length > PRE_ROLL * context.sampleRate) recorder.chunks.shift();
      for (const value of data) peak = Math.max(peak, Math.abs(value));
      if (++count % 12 === 0) {
        onLevel(peak);
        peak = 0;
      }
    };
    context.createMediaStreamSource(stream).connect(node);
    await context.resume();
    return recorder;
  }

  /** 実際に使われているマイクのID。 */
  get deviceId(): string {
    return this.stream.getAudioTracks()[0]?.getSettings().deviceId ?? "";
  }

  start(): void {
    this.recording = true;
  }

  async stop(): Promise<Blob> {
    await new Promise((resolve) => setTimeout(resolve, POST_ROLL * 1000));
    this.recording = false;
    const length = this.chunks.reduce((sum, chunk) => sum + chunk.length, 0);
    const buffer = new ArrayBuffer(44 + length * 4);
    const view = new DataView(buffer);
    const ascii = (offset: number, text: string) => [...text].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
    const rate = this.context.sampleRate;
    ascii(0, "RIFF");
    view.setUint32(4, 36 + length * 4, true);
    ascii(8, "WAVEfmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 3, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, rate, true);
    view.setUint32(28, rate * 4, true);
    view.setUint16(32, 4, true);
    view.setUint16(34, 32, true);
    ascii(36, "data");
    view.setUint32(40, length * 4, true);
    let offset = 44;
    for (const chunk of this.chunks) {
      for (const value of chunk) {
        view.setFloat32(offset, value, true);
        offset += 4;
      }
    }
    this.chunks = [];
    return new Blob([buffer], { type: "audio/wav" });
  }

  close(): void {
    this.stream.getTracks().forEach((track) => track.stop());
    void this.context.close();
  }
}
