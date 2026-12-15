// Menggambar gelombang audio di <canvas>, lengkap dengan warna hasil per bagian.
import type { AnalysisResult, Verdict } from "./api";

export const BAR_W = 3;
export const GAP = 2;
export const PAD_LEFT = 16;

export const verdictOf = (p: number): Verdict => (p >= 0.7 ? "palsu" : p <= 0.3 ? "asli" : "ragu");

const cssVar = (name: string): string =>
  getComputedStyle(document.documentElement).getPropertyValue(name).trim();

export function formatTime(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

export function computePeaks(buffer: AudioBuffer, n: number): Float32Array {
  const data = buffer.getChannelData(0);
  const step = Math.max(1, Math.floor(data.length / n));
  const out = new Float32Array(n);
  let max = 1e-6;
  for (let i = 0; i < n; i++) {
    let m = 0;
    const start = i * step;
    const end = Math.min(data.length, start + step);
    for (let j = start; j < end; j += 4) {
      const v = Math.abs(data[j]);
      if (v > m) m = v;
    }
    out[i] = m;
    if (m > max) max = m;
  }
  for (let i = 0; i < n; i++) out[i] = Math.sqrt(out[i] / max); // akar supaya bagian pelan tetap terlihat
  return out;
}

export interface WaveState {
  peaks: Float32Array | null;
  duration: number;
  result: AnalysisResult | null;
  sweep: number;               // progres animasi pewarnaan, 0..1
  liveLevels: number[] | null; // level mikrofon saat merekam
  playhead: number | null;     // detik, atau null bila tidak diputar
}

export class Waveform {
  private ctx: CanvasRenderingContext2D;

  constructor(private canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas 2D tidak didukung");
    this.ctx = ctx;
  }

  barCount(): number {
    const w = this.canvas.getBoundingClientRect().width;
    return Math.max(20, Math.floor((w - PAD_LEFT * 2) / (BAR_W + GAP)));
  }

  resize(): void {
    const dpr = window.devicePixelRatio || 1;
    const { width, height } = this.canvas.getBoundingClientRect();
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  /** Posisi klik (piksel dari kiri canvas) menjadi fraksi 0..1 dari durasi audio. */
  fractionAt(clientX: number, nBars: number): number {
    const r = this.canvas.getBoundingClientRect();
    const span = nBars * (BAR_W + GAP);
    return Math.min(1, Math.max(0, (clientX - r.left - PAD_LEFT) / span));
  }

  private colorAt(t: number, result: AnalysisResult | null): string {
    if (!result) return cssVar("--bar");
    const ws = result.windows.filter((w) => t >= w.start && t <= w.end);
    if (!ws.length) return cssVar("--bar-off");
    const p = ws.reduce((a, w) => a + w.prob_fake, 0) / ws.length;
    return cssVar(`--${verdictOf(p)}`);
  }

  draw(s: WaveState): void {
    const { ctx } = this;
    const W = this.canvas.clientWidth;
    const H = this.canvas.clientHeight;
    ctx.clearRect(0, 0, W, H);
    const mid = H / 2 - 8;
    const amp = H / 2 - 30;
    const bar = (i: number, h: number) => ctx.fillRect(PAD_LEFT + i * (BAR_W + GAP), mid - h, BAR_W, h * 2);

    if (s.liveLevels) {
      ctx.fillStyle = cssVar("--palsu");
      s.liveLevels.slice(-this.barCount()).forEach((v, i) => bar(i, Math.max(2, v * amp)));
      return;
    }
    if (!s.peaks) {
      ctx.fillStyle = cssVar("--bar-off");
      const n = this.barCount();
      for (let i = 0; i < n; i++) bar(i, 2 + 3 * Math.abs(Math.sin(i * 0.37) * Math.sin(i * 0.11)));
      return;
    }

    const n = s.peaks.length;
    for (let i = 0; i < n; i++) {
      const t = ((i + 0.5) / n) * s.duration;
      ctx.fillStyle = i / n <= s.sweep ? this.colorAt(t, s.result) : cssVar("--bar");
      bar(i, Math.max(1.5, s.peaks[i] * amp));
    }
    if (s.result && s.duration > 0) {
      ctx.fillStyle = cssVar("--muted");
      ctx.font = "500 12px 'Plus Jakarta Sans', system-ui, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(formatTime(s.duration), W - 16, H - 12);
    }
    if (s.result && s.playhead !== null && s.duration > 0) {
      const x = PAD_LEFT + (s.playhead / s.duration) * (n * (BAR_W + GAP));
      ctx.fillStyle = cssVar("--ink");
      ctx.fillRect(x - 1, 10, 2, H - 36);
    }
  }
}
