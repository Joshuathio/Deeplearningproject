// Merekam dari mikrofon dengan MediaRecorder, sambil melaporkan level suara untuk gelombang langsung.

export interface RecorderCallbacks {
  onLevel: (level: number) => void;      // 0..1, kira-kira tiap 45 ms
  onTick: (seconds: number) => void;     // tiap 250 ms
  onDone: (file: File) => void;
}

export class RecorderError extends Error {}

const MIME_CANDIDATES = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg"];

export class VoiceRecorder {
  private recorder: MediaRecorder | null = null;
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private raf = 0;
  private timer = 0;

  constructor(private maxSeconds: number, private cb: RecorderCallbacks) {}

  get recording(): boolean {
    return this.recorder?.state === "recording";
  }

  async start(): Promise<void> {
    if (!navigator.mediaDevices || typeof MediaRecorder === "undefined") {
      throw new RecorderError("Browser ini tidak bisa merekam. Gunakan Chrome, Edge, atau Firefox versi terbaru, atau unggah file.");
    }
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      });
    } catch {
      throw new RecorderError(window.isSecureContext
        ? "Izin mikrofon ditolak. Izinkan mikrofon untuk situs ini di pengaturan browser, lalu coba lagi."
        : "Mikrofon hanya bisa dipakai lewat https atau localhost.");
    }
    const stream = this.stream;
    const mimeType = MIME_CANDIDATES.find((t) => MediaRecorder.isTypeSupported(t));
    const rec = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    this.recorder = rec;
    const chunks: Blob[] = [];
    rec.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
    rec.onstop = () => {
      this.cleanup();
      const mime = rec.mimeType || "audio/webm";
      const ext = mime.includes("mp4") ? "m4a" : mime.includes("ogg") ? "ogg" : "webm";
      this.cb.onDone(new File(chunks, `rekaman.${ext}`, { type: mime }));
    };

    // level mikrofon
    this.audioCtx = new AudioContext();
    const analyser = this.audioCtx.createAnalyser();
    analyser.fftSize = 1024;
    this.audioCtx.createMediaStreamSource(stream).connect(analyser);
    const buf = new Float32Array(analyser.fftSize);
    let last = 0;
    const tick = (now: number) => {
      if (now - last > 45) {
        analyser.getFloatTimeDomainData(buf);
        let s = 0;
        for (const v of buf) s += v * v;
        this.cb.onLevel(Math.min(1, Math.sqrt(Math.sqrt(s / buf.length)) * 1.6));
        last = now;
      }
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);

    const t0 = Date.now();
    const update = () => {
      const sec = (Date.now() - t0) / 1000;
      this.cb.onTick(sec);
      if (sec >= this.maxSeconds) this.stop();
    };
    update();
    this.timer = window.setInterval(update, 250);
    rec.start();
  }

  stop(): void {
    if (this.recorder?.state === "recording") this.recorder.stop();
  }

  private cleanup(): void {
    this.stream?.getTracks().forEach((t) => t.stop());
    clearInterval(this.timer);
    cancelAnimationFrame(this.raf);
    void this.audioCtx?.close();
    this.audioCtx = null;
    this.stream = null;
  }
}
