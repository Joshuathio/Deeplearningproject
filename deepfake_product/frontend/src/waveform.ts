// Menggambar gelombang audio di <canvas>, lengkap dengan warna hasil per bagian dan animasinya.
import type { AnalysisResult, AnalysisWindow, Verdict } from "./api";

export const BAR_W = 3;
export const GAP = 2;
export const PAD_LEFT = 16;

const MAGNET_RADIUS = 60;     // px
const GLOW_MS = 260;          // kilau potongan yang baru menyala
const RIPPLE_MS = 450;

export const verdictOf = (p: number): Verdict => (p >= 0.7 ? "palsu" : p <= 0.3 ? "asli" : "ragu");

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

export interface Span { start: number; end: number }

export interface WaveState {
  peaks: Float32Array | null;
  duration: number;
  result: AnalysisResult | null;
  liveLevels: number[] | null;  // level mikrofon saat merekam
  playhead: number | null;      // detik, atau null bila tidak diputar
  level: number;                // volume saat diputar, 0..1
  scan: number | null;          // posisi garis pindai saat memproses, 0..1, atau null
  revealMs: number | null;      // ms sejak reveal dimulai, atau null bila semua sudah menyala
  revealSpread: number;         // ms dari potongan pertama sampai terakhir
  hoverX: number | null;        // piksel dari kiri canvas di bawah kursor, atau null
  hoverWin: Span | null;        // bagian yang disorot karena hover
  activeWin: Span | null;       // bagian yang sedang diputar (mode "dengarkan yang mencurigakan")
}

export const newState = (): WaveState => ({
  peaks: null, duration: 0, result: null, liveLevels: null, playhead: null, level: 0,
  scan: null, revealMs: null, revealSpread: 0, hoverX: null, hoverWin: null, activeWin: null,
});

interface Ripple { x: number; t0: number }
interface BarMeta { verdict: Verdict | "none"; lit: number }  // lit: 0..1 urutan menyala

export class Waveform {
  private ctx: CanvasRenderingContext2D;
  private colors: Record<string, string> = {};
  private meta: BarMeta[] = [];
  private metaFor: { result: AnalysisResult | null; peaks: Float32Array | null; duration: number } | null = null;
  private magK = 0;
  private magX = 0;
  private lastNow = 0;
  private ripple: Ripple | null = null;
  /** false untuk prefers-reduced-motion: tanpa magnet, riak, atau kilau. */
  motion = true;

  constructor(private canvas: HTMLCanvasElement) {
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas 2D tidak didukung");
    this.ctx = ctx;
    this.refreshColors();
  }

  /** Baca variabel CSS sekali; panggil lagi hanya saat tema berubah. */
  refreshColors(): void {
    const cs = getComputedStyle(document.documentElement);
    for (const k of ["bar", "bar-off", "asli", "ragu", "palsu", "accent", "muted", "ink"]) {
      this.colors[k] = cs.getPropertyValue(`--${k}`).trim();
    }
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

  /** Waktu (detik) pada posisi X, atau null bila belum ada gelombang. */
  timeAt(clientX: number, s: WaveState): number | null {
    if (!s.peaks || s.duration <= 0) return null;
    return this.fractionAt(clientX, s.peaks.length) * s.duration;
  }

  /** Bagian hasil analisis di posisi X: yang mencakup waktu itu dan pusatnya paling dekat. */
  windowAt(clientX: number, s: WaveState): AnalysisWindow | null {
    const t = this.timeAt(clientX, s);
    if (t === null || !s.result) return null;
    let best: AnalysisWindow | null = null;
    let bestDist = Infinity;
    for (const w of s.result.windows) {
      if (t < w.start || t > w.end) continue;
      const d = Math.abs((w.start + w.end) / 2 - t);
      if (d < bestDist) { best = w; bestDist = d; }
    }
    return best;
  }

  /** Riak singkat di posisi X (piksel dari kiri canvas), untuk layar sentuh. */
  pulseAt(x: number): void {
    if (this.motion) this.ripple = { x, t0: performance.now() };
  }

  // ------------------------------------------------------------ meta per bar
  private buildMeta(s: WaveState): void {
    const n = s.peaks?.length ?? 0;
    this.meta = [];
    this.metaFor = { result: s.result, peaks: s.peaks, duration: s.duration };
    if (!s.peaks || !s.result || s.duration <= 0) return;
    const ws = s.result.windows;
    const nw = ws.length;
    let carry = 0;
    for (let i = 0; i < n; i++) {
      const t = ((i + 0.5) / n) * s.duration;
      let first = -1;
      let sum = 0;
      let cnt = 0;
      for (let k = 0; k < nw; k++) {
        if (t >= ws[k].start && t <= ws[k].end) {
          if (first < 0) first = k;
          sum += ws[k].prob_fake;
          cnt++;
        }
      }
      if (first >= 0) carry = nw > 1 ? first / (nw - 1) : 0;
      this.meta.push({ verdict: cnt ? verdictOf(sum / cnt) : "none", lit: carry });
    }
  }

  // ------------------------------------------------------------ gambar
  /** Menggambar satu frame. Mengembalikan true bila masih ada animasi internal yang berjalan. */
  draw(s: WaveState, now: number): boolean {
    const { ctx, colors } = this;
    const W = this.canvas.clientWidth;
    const H = this.canvas.clientHeight;
    const dt = Math.min(50, this.lastNow ? now - this.lastNow : 16);
    this.lastNow = now;
    ctx.clearRect(0, 0, W, H);
    const mid = H / 2 - 8;
    const amp = H / 2 - 30;
    const step = BAR_W + GAP;
    let more = false;

    // magnet kursor: kekuatan dan posisi diperhalus supaya jatuh-off terasa lembut
    const magOn = this.motion && s.hoverX !== null && !s.liveLevels && s.scan === null;
    const target = magOn ? 1 : 0;
    if (magOn) {
      if (this.magK < 0.01) this.magX = s.hoverX as number;
      this.magX += ((s.hoverX as number) - this.magX) * (1 - Math.exp(-dt / 45));
      if (Math.abs((s.hoverX as number) - this.magX) > 0.5) more = true;
    }
    this.magK += (target - this.magK) * (1 - Math.exp(-dt / 90));
    if (Math.abs(target - this.magK) > 0.01) more = true; else this.magK = target;

    const bump = (x: number): number => {
      if (this.magK <= 0) return 0;
      const k = Math.max(0, 1 - Math.abs(x - this.magX) / MAGNET_RADIUS);
      return amp * 0.22 * k * k * this.magK;
    };
    const pulse = (x: number): number => {
      if (s.playhead === null || s.level <= 0 || s.duration <= 0 || !s.peaks) return 0;
      const px = PAD_LEFT + (s.playhead / s.duration) * (s.peaks.length * step);
      const k = Math.max(0, 1 - Math.abs(x - px) / 90);
      return amp * 0.5 * k * k * s.level;
    };
    const limit = mid - 6;
    const bar = (i: number, h: number, grow = 0) => {
      const x = PAD_LEFT + i * step;
      const hh = Math.min(limit, h + bump(x + BAR_W / 2) + pulse(x + BAR_W / 2) + grow);
      ctx.fillRect(x, mid - hh, BAR_W, hh * 2);
    };

    // ---- rekaman langsung
    if (s.liveLevels) {
      ctx.fillStyle = colors.palsu;
      s.liveLevels.slice(-this.barCount()).forEach((v, i) => bar(i, Math.max(2, v * amp)));
      return more;
    }

    // ---- belum ada rekaman: bar placeholder
    if (!s.peaks) {
      ctx.fillStyle = colors["bar-off"];
      const n = this.barCount();
      for (let i = 0; i < n; i++) bar(i, 2 + 3 * Math.abs(Math.sin(i * 0.37) * Math.sin(i * 0.11)));
      this.drawScan(s, n, H);
      return more;
    }

    const n = s.peaks.length;
    const total = n * step;
    const xOf = (t: number) => PAD_LEFT + (t / s.duration) * total;
    if (!this.metaFor || this.metaFor.result !== s.result || this.metaFor.peaks !== s.peaks || this.metaFor.duration !== s.duration) {
      this.buildMeta(s);
    }

    // ---- sorotan latar: bagian yang dihover dan bagian yang sedang diputar
    const band = (sp: Span | null, alpha: number) => {
      if (!sp || s.duration <= 0) return;
      ctx.globalAlpha = alpha;
      ctx.fillStyle = colors.accent;
      const x0 = Math.max(PAD_LEFT, xOf(sp.start));
      const x1 = Math.min(PAD_LEFT + total, xOf(sp.end));
      ctx.fillRect(x0, 6, Math.max(2, x1 - x0), H - 30);
      ctx.globalAlpha = 1;
    };
    band(s.hoverWin, 0.1);
    band(s.activeWin, 0.18);

    // ---- bar
    const reveal = s.result && s.revealMs !== null ? s.revealMs : null;
    if (reveal !== null && this.motion) more = true;
    for (let i = 0; i < n; i++) {
      const m = this.meta[i];
      let fill = colors.bar;
      let glow = 0;
      if (s.result && m) {
        const litAt = m.lit * s.revealSpread;
        const age = reveal === null ? Infinity : reveal - litAt;
        if (age >= 0) {
          fill = m.verdict === "none" ? colors["bar-off"] : colors[m.verdict];
          if (age < GLOW_MS) glow = 1 - age / GLOW_MS;
        }
      }
      ctx.fillStyle = fill;
      const base = Math.max(1.5, s.peaks[i] * amp);
      bar(i, base, glow * 6);
      if (glow > 0) {
        ctx.globalAlpha = glow * 0.55;
        ctx.fillStyle = "#ffffff";
        bar(i, base, glow * 6);
        ctx.globalAlpha = 1;
      }
    }

    // ---- garis waktu
    if (s.result && s.duration > 0) {
      const every = s.duration <= 40 ? 5 : s.duration <= 120 ? 10 : 30;
      ctx.fillStyle = colors.muted;
      ctx.font = "500 11px 'Plus Jakarta Sans', system-ui, sans-serif";
      ctx.textAlign = "center";
      for (let t = every; t < s.duration - every * 0.4; t += every) {
        const x = xOf(t);
        ctx.fillRect(x - 0.5, H - 28, 1, 4);
        ctx.fillText(formatTime(t), x, H - 11);
      }
      ctx.textAlign = "right";
      ctx.font = "500 12px 'Plus Jakarta Sans', system-ui, sans-serif";
      ctx.fillText(formatTime(s.duration), W - 16, H - 11);
    }

    // ---- garis hover
    if (s.result && s.hoverX !== null && s.duration > 0) {
      ctx.globalAlpha = 0.6;
      ctx.fillStyle = colors.muted;
      ctx.fillRect(s.hoverX - 0.5, 10, 1, H - 36);
      ctx.globalAlpha = 1;
    }

    this.drawScan(s, n, H);

    // ---- playhead
    if (s.result && s.playhead !== null && s.duration > 0) {
      ctx.fillStyle = colors.ink;
      ctx.fillRect(xOf(s.playhead) - 1, 10, 2, H - 36);
    }

    // ---- riak (layar sentuh)
    if (this.ripple) {
      const p = (now - this.ripple.t0) / RIPPLE_MS;
      if (p >= 1) this.ripple = null;
      else {
        ctx.globalAlpha = (1 - p) * 0.5;
        ctx.strokeStyle = colors.accent;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(this.ripple.x, mid, 8 + p * 46, 0, Math.PI * 2);
        ctx.stroke();
        ctx.globalAlpha = 1;
        more = true;
      }
    }
    return more;
  }

  private drawScan(s: WaveState, n: number, H: number): void {
    if (s.scan === null) return;
    const { ctx } = this;
    const x = PAD_LEFT + s.scan * (n * (BAR_W + GAP));
    ctx.fillStyle = this.colors.accent;
    ctx.globalAlpha = 0.14;
    ctx.fillRect(x - 56, 10, 56, H - 36);
    ctx.globalAlpha = 1;
    ctx.fillRect(x - 1, 10, 2, H - 36);
  }
}
