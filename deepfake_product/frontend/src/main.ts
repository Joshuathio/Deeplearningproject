import "./style.css";
import { analyzeAudio, type AnalysisResult, type AnalysisWindow, type Verdict } from "./api";
import { VoiceRecorder, RecorderError } from "./recorder";
import { Waveform, computePeaks, formatTime, newState, type WaveState } from "./waveform";

const MAX_BYTES = 25 * 1024 * 1024;
const MAX_REC_S = 60;
const IDLE_HINT = window.matchMedia("(pointer: coarse)").matches
  ? "Ketuk di sini untuk memilih file audio"
  : "Tarik file audio ke sini, atau klik untuk memilih";

// satu sumber kebenaran untuk prefers-reduced-motion, ikut berubah tanpa muat ulang
const reduceMQ = window.matchMedia("(prefers-reduced-motion: reduce)");
let reduceMotion = reduceMQ.matches;

function el<T extends HTMLElement = HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Elemen #${id} tidak ditemukan`);
  return node as T;
}
const store = {
  get(k: string): string | null { try { return localStorage.getItem(k); } catch { return null; } },
  set(k: string, v: string | null): void {
    try { if (v === null) localStorage.removeItem(k); else localStorage.setItem(k, v); } catch { /* penyimpanan tidak tersedia */ }
  },
};

const strip = el("strip");
const stripWrap = el("stripWrap");
const hint = el("stripHint");
const fileInput = el<HTMLInputElement>("fileInput");
const recBtn = el<HTMLButtonElement>("recBtn");
const againBtn = el<HTMLButtonElement>("againBtn");
const statusEl = el("status");
const errorEl = el("error");
const resultEl = el("result");
const player = el<HTMLAudioElement>("player");
const tip = el("tip");
const fileInfo = el("fileInfo");
const themeBtn = el<HTMLButtonElement>("themeBtn");
const themeMeta = document.querySelector<HTMLMetaElement>('meta[name="theme-color"]')!;
const pickLabel = document.querySelector<HTMLLabelElement>('label[for="fileInput"]')!;
const actionsEl = document.querySelector<HTMLElement>(".actions")!;
const wave = new Waveform(el<HTMLCanvasElement>("wave"));
wave.motion = !reduceMotion;

type StripState = "idle" | "drag" | "countdown" | "busy" | "ready" | "recording";

const state: WaveState = newState();
let lastBuffer: AudioBuffer | null = null;
let objectUrl: string | null = null;
let busy = false;
let resultToken = 0; // bertambah tiap file baru atau reset, untuk membatalkan callback yang tertunda

const fmtNum = (n: number) => n.toLocaleString("id-ID", { maximumFractionDigits: 1 });
const setStatus = (t = "") => { statusEl.textContent = t; };
function showError(t = ""): void {
  errorEl.textContent = t;
  errorEl.hidden = !t;
}
function setBusy(on: boolean): void {
  busy = on;
  recBtn.disabled = on;
  fileInput.disabled = on;
  pickLabel.setAttribute("aria-disabled", String(on));
}

// ================================================================ loop gambar terpusat
// Satu loop rAF yang hanya hidup selama ada yang beranimasi, dan berhenti saat tab tersembunyi.
let raf = 0;
const anims = new Set<(now: number) => boolean>(); // mengembalikan true selama masih berjalan
let scanStart: number | null = null;
let revealStart: number | null = null;
let revealTotal = 0;

function invalidate(): void {
  if (raf || document.hidden) return;
  raf = requestAnimationFrame(frame);
}

function frame(now: number): void {
  raf = 0;
  let more = false;

  if (scanStart !== null) { state.scan = ((now - scanStart) % 1600) / 1600; more = true; }

  if (revealStart !== null) {
    const t = now - revealStart;
    if (t >= revealTotal) { revealStart = null; state.revealMs = null; }
    else { state.revealMs = t; more = true; }
  }

  const playing = !player.paused && !player.ended && state.result !== null;
  if (playing) {
    state.playhead = player.currentTime;
    updateLevel();
    playlistTick(now);
    more = true;
  } else {
    state.level = 0;
    state.playhead = state.result && player.currentTime > 0 ? player.currentTime : null;
  }

  for (const fn of [...anims]) {
    if (fn(now)) more = true; else anims.delete(fn);
  }
  if (wave.draw(state, now)) more = true;
  if (more) invalidate();
}

function startScan(): void {
  if (reduceMotion) return; // diganti titik statis lewat CSS
  scanStart = performance.now();
  invalidate();
}
function stopScan(): void {
  scanStart = null;
  state.scan = null;
  invalidate();
}
const setStrip = (s: StripState) => {
  strip.dataset.state = s;
  if (s === "busy") startScan(); else stopScan();
};

function resize(): void {
  wave.resize();
  if (lastBuffer) state.peaks = computePeaks(lastBuffer, wave.barCount());
  applyPin();
  invalidate();
}

// ================================================================ audio (analisis saat diputar)
let actx: AudioContext | null = null;
let analyser: AnalyserNode | null = null;
let outGain: GainNode | null = null;
let graphFailed = false;
const levelBuf = new Uint8Array(1024);

function getCtx(): AudioContext | null {
  if (!actx) {
    try { actx = new AudioContext(); } catch { return null; }
  }
  return actx;
}
/** Hubungkan pemutar ke grafik audio sekali saja (createMediaElementSource hanya boleh satu kali per elemen). */
function ensureGraph(): void {
  if (analyser || graphFailed) { if (actx?.state === "suspended") void actx.resume(); return; }
  const ctx = getCtx();
  if (!ctx) { graphFailed = true; return; }
  let src: MediaElementAudioSourceNode | null = null;
  try {
    src = ctx.createMediaElementSource(player);
    const an = ctx.createAnalyser();
    an.fftSize = 1024;
    const g = ctx.createGain();
    src.connect(an);
    an.connect(g);
    g.connect(ctx.destination);
    analyser = an;
    outGain = g;
  } catch {
    graphFailed = true;
    analyser = null;
    outGain = null;
    try { src?.connect(ctx.destination); } catch { /* suara tetap lewat elemen audio */ }
  }
  if (ctx.state === "suspended") void ctx.resume();
}
function updateLevel(): void {
  if (!analyser || reduceMotion) { state.level = 0; return; }
  analyser.getByteTimeDomainData(levelBuf);
  let sum = 0;
  for (const v of levelBuf) { const d = (v - 128) / 128; sum += d * d; }
  const target = Math.min(1, Math.sqrt(sum / levelBuf.length) * 3.2);
  state.level += (target - state.level) * 0.35;
}
function setOutGain(g: number): void {
  if (outGain) outGain.gain.value = g; else player.volume = g;
}

// ================================================================ file info
function fmtSize(bytes: number): string {
  return bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${fmtNum(bytes / (1024 * 1024))} MB`;
}
function setFileInfo(file: File | null, durationS?: number): void {
  fileInfo.hidden = !file;
  if (!file) return;
  const name = file.name || "Rekaman";
  el("fileName").textContent = name;
  el("fileName").title = name;
  el("fileMeta").textContent = [fmtSize(file.size), durationS ? formatTime(durationS) : ""].filter(Boolean).join(" · ");
}

// ================================================================ tema
type Theme = "auto" | "light" | "dark";
const THEME_LABEL: Record<Theme, string> = { auto: "Otomatis", light: "Terang", dark: "Gelap" };
const THEME_NEXT: Record<Theme, Theme> = { auto: "light", light: "dark", dark: "auto" };
let theme: Theme = "auto";
{
  const saved = store.get("theme");
  if (saved === "light" || saved === "dark") theme = saved;
}

function syncThemeColor(): void {
  themeMeta.content = getComputedStyle(document.documentElement).getPropertyValue("--paper").trim();
}
function applyTheme(t: Theme, byUser: boolean): void {
  const root = document.documentElement;
  if (byUser && !reduceMotion) {
    root.classList.add("theming"); // transisi warna 200 ms, hanya sementara
    window.setTimeout(() => root.classList.remove("theming"), 300);
    themeBtn.classList.remove("spin");
    void themeBtn.offsetWidth;
    themeBtn.classList.add("spin");
  }
  theme = t;
  if (t === "auto") root.removeAttribute("data-theme");
  else root.setAttribute("data-theme", t);
  if (byUser) store.set("theme", t === "auto" ? null : t);
  themeBtn.dataset.mode = t;
  el("themeLabel").textContent = THEME_LABEL[t];
  themeBtn.setAttribute("aria-label", `Tema: ${THEME_LABEL[t]}. Klik untuk mengganti.`);
  syncThemeColor();
  wave.refreshColors();
  invalidate();
}

// ================================================================ tooltip dan daftar bagian
const VERDICT_LABEL: Record<Verdict, string> = { asli: "Suara orang", ragu: "Belum pasti", palsu: "Buatan AI" };
const range = (w: { start: number; end: number }) => `${formatTime(w.start)} – ${formatTime(w.end)}`;
let tipTimer = 0;
const isCoarse = () => window.matchMedia("(pointer: coarse)").matches;
const localX = (clientX: number) => clientX - strip.getBoundingClientRect().left;

function hideTip(): void {
  clearTimeout(tipTimer);
  tip.hidden = true;
  if (state.hoverX !== null || state.hoverWin) {
    state.hoverX = null;
    state.hoverWin = null;
    invalidate();
  }
}
function showTip(clientX: number): void {
  if (!state.result || !state.peaks) return;
  const t = wave.timeAt(clientX, state);
  if (t === null) return;
  const w = wave.windowAt(clientX, state);
  state.hoverX = localX(clientX);
  state.hoverWin = w ? { start: w.start, end: w.end } : null;
  el("tipTime").textContent = w ? range(w) : formatTime(t);
  el("tipLabel").textContent = w
    ? `${VERDICT_LABEL[w.verdict]} · skor ${Math.round(w.prob_fake * 100)}`
    : "Hening, tidak diperiksa";
  const dot = el("tipDot");
  if (w) dot.dataset.v = w.verdict; else delete dot.dataset.v;
  tip.hidden = false;
  const box = stripWrap.getBoundingClientRect();
  const half = tip.offsetWidth / 2;
  const x = Math.min(box.width - half - 4, Math.max(half + 4, clientX - box.left));
  tip.style.left = `${x}px`;
  invalidate();
}

function seekTo(seconds: number): void {
  if (!(Number.isFinite(player.duration) && player.duration > 0)) return;
  stopPlaylist();
  player.currentTime = Math.min(seconds, player.duration);
  void player.play();
}

function partButton(w: AnalysisWindow): HTMLLIElement {
  const score = Math.round(w.prob_fake * 100);
  const li = document.createElement("li");
  const b = document.createElement("button");
  b.type = "button";
  b.className = "part";
  b.setAttribute("aria-label", `Putar ${formatTime(w.start)} sampai ${formatTime(w.end)}, ${VERDICT_LABEL[w.verdict]}, skor ${score}`);
  b.innerHTML =
    '<span class="part-time"></span>' +
    '<span class="part-tag"><i class="dot"></i><span class="part-label"></span></span>' +
    '<span class="part-score"></span>' +
    '<svg class="part-play" viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4v16l13-8z"/></svg>';
  b.querySelector(".part-time")!.textContent = range(w);
  b.querySelector<HTMLElement>(".part-tag")!.dataset.v = w.verdict;
  b.querySelector(".part-label")!.textContent = VERDICT_LABEL[w.verdict];
  b.querySelector(".part-score")!.textContent = `skor ${score}`;
  b.addEventListener("click", () => seekTo(w.start));
  li.append(b);
  return li;
}

/** Sampai 3 bagian berverdict palsu dengan skor tertinggi, tanpa bagian yang hampir sama. */
function topSuspects(ws: AnalysisWindow[]): AnalysisWindow[] {
  const picked: AnalysisWindow[] = [];
  const sorted = ws.filter((w) => w.verdict === "palsu").sort((a, b) => b.prob_fake - a.prob_fake);
  for (const w of sorted) {
    const overlaps = picked.some((p) => Math.min(p.end, w.end) - Math.max(p.start, w.start) > (w.end - w.start) / 2);
    if (!overlaps) picked.push(w);
    if (picked.length === 3) break;
  }
  return picked;
}

function renderParts(d: AnalysisResult): void {
  const suspects = topSuspects(d.windows);
  el("suspects").hidden = suspects.length === 0;
  el("suspectList").replaceChildren(...suspects.map(partButton));
  el("partsList").replaceChildren(...d.windows.map(partButton));
}

// ================================================================ mode "dengarkan bagian mencurigakan"
interface Seg { start: number; end: number; prob: number }
const FADE_MS = 60; // fade singkat di tiap lompatan supaya tidak ada bunyi klik
let playlist: { segs: Seg[]; idx: number; inAt: number } | null = null;
const playBtn = el<HTMLButtonElement>("playSuspects");
const badge = el("partBadge");

/** Gabungkan potongan palsu yang bertumpuk jadi satu bagian, ambil maksimal 5 dengan skor tertinggi, urut waktu. */
function buildSegments(ws: AnalysisWindow[]): Seg[] {
  const merged: Seg[] = [];
  for (const w of ws.filter((x) => x.verdict === "palsu").sort((a, b) => a.start - b.start)) {
    const last = merged[merged.length - 1];
    if (last && w.start <= last.end + 0.05) {
      last.end = Math.max(last.end, w.end);
      last.prob = Math.max(last.prob, w.prob_fake);
    } else merged.push({ start: w.start, end: w.end, prob: w.prob_fake });
  }
  return merged.sort((a, b) => b.prob - a.prob).slice(0, 5).sort((a, b) => a.start - b.start);
}

function updatePlaylistUi(): void {
  const on = playlist !== null;
  playBtn.setAttribute("aria-pressed", String(on));
  el("playSuspectsLabel").textContent = on ? "Hentikan" : "Dengarkan bagian mencurigakan";
  badge.hidden = !on;
  if (!playlist) { el("playlistStatus").textContent = ""; return; }
  const { segs, idx } = playlist;
  const text = `Bagian ${idx + 1} dari ${segs.length}`;
  badge.textContent = text;
  el("playlistStatus").textContent = `${text}, ${range(segs[idx])}`;
}
function gotoSeg(i: number): void {
  if (!playlist) return;
  playlist.idx = i;
  playlist.inAt = performance.now();
  setOutGain(0);
  player.currentTime = playlist.segs[i].start;
  state.activeWin = { start: playlist.segs[i].start, end: playlist.segs[i].end };
  void player.play();
  updatePlaylistUi();
  invalidate();
}
function startPlaylist(): void {
  if (!state.result || !(Number.isFinite(player.duration) && player.duration > 0)) return;
  const segs = buildSegments(state.result.windows).map((s) => ({ ...s, end: Math.min(s.end, player.duration) }));
  if (!segs.length) return;
  if (!reduceMotion) ensureGraph();
  playlist = { segs, idx: 0, inAt: performance.now() };
  gotoSeg(0);
}
function stopPlaylist(pause = false): void {
  if (!playlist) return;
  playlist = null;
  state.activeWin = null;
  setOutGain(1);
  updatePlaylistUi();
  if (pause) player.pause();
  invalidate();
}
function playlistTick(now: number): void {
  if (!playlist) return;
  const seg = playlist.segs[playlist.idx];
  const t = player.currentTime;
  let g = Math.min(1, (now - playlist.inAt) / FADE_MS);
  g = Math.min(g, Math.max(0, ((seg.end - t) * 1000) / FADE_MS));
  setOutGain(g);
  if (t >= seg.end - 0.005) {
    if (playlist.idx + 1 < playlist.segs.length) gotoSeg(playlist.idx + 1);
    else stopPlaylist(true);
  }
}

// ================================================================ alur utama
async function handleFile(file: File | undefined): Promise<void> {
  if (!file || busy) return;
  showError();
  if (file.size > MAX_BYTES) {
    showError("File lebih dari 25 MB. Potong rekamannya atau kirim versi yang lebih pendek.");
    return;
  }
  resultToken++;
  stopPlaylist();
  state.result = null;
  state.revealMs = null;
  revealStart = null;
  hideTip();
  resultEl.hidden = true;
  resultEl.classList.remove("is-in", "is-out");
  el("resultLive").textContent = "";
  actionsEl.hidden = false;
  actionsEl.classList.remove("is-leaving");
  setFileInfo(file);
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(file);
  player.src = objectUrl;

  setBusy(true);
  setStrip("busy");
  hint.textContent = file.name || "Rekaman";
  setStatus("Membaca audio…");

  state.peaks = null;
  state.duration = 0;
  lastBuffer = null;
  try {
    const ac = new AudioContext();
    lastBuffer = await ac.decodeAudioData(await file.arrayBuffer());
    void ac.close();
    state.duration = lastBuffer.duration;
    state.peaks = computePeaks(lastBuffer, wave.barCount());
    setFileInfo(file, lastBuffer.duration);
  } catch {
    lastBuffer = null; // format yang tidak bisa dibaca browser (misalnya AMR) tetap dikirim ke server
  }
  invalidate();

  setStatus("Memeriksa rekaman…");
  try {
    const data = await analyzeAudio(file);
    state.result = data;
    if (!state.peaks) {
      state.duration = data.duration_s;
      state.peaks = new Float32Array(wave.barCount()).fill(0.5);
    }
    showResult(data);
    setFileInfo(file, data.duration_s);
    setStatus();
    setStrip("ready");
    hint.textContent = "";
  } catch (e) {
    showError(e instanceof Error ? e.message : String(e));
    setFileInfo(null);
    setStatus();
    setStrip("idle");
    hint.textContent = IDLE_HINT;
    state.peaks = null;
    lastBuffer = null;
    invalidate();
  } finally {
    setBusy(false);
  }
}

function verdictCopy(d: AnalysisResult): { title: string; text: string } {
  const n = d.windows.length;
  const nFake = d.windows.filter((w) => w.verdict === "palsu").length;
  const nReal = d.windows.filter((w) => w.verdict === "asli").length;
  switch (d.verdict) {
    case "palsu":
      return {
        title: "Kemungkinan besar buatan AI",
        text: n > 1
          ? `${nFake} dari ${n} bagian rekaman terdengar seperti suara sintetis atau hasil voice cloning.`
          : "Rekaman ini terdengar seperti suara sintetis atau hasil voice cloning.",
      };
    case "asli":
      return {
        title: "Kemungkinan besar suara orang asli",
        text: nFake > 0
          ? `Sebagian besar terdengar asli, tapi ${nFake} dari ${n} bagian terdengar mencurigakan. Dengarkan bagian yang berwarna merah.`
          : "Tidak ada bagian yang terdengar seperti suara buatan AI.",
      };
    default:
      return {
        title: "Belum bisa dipastikan",
        text: n > 1
          ? `${nReal} bagian terdengar seperti suara orang dan ${nFake} bagian seperti buatan AI. Sebaiknya cek langsung ke orangnya.`
          : "Rekaman ini berada di antara suara orang dan suara buatan AI. Sebaiknya cek langsung ke orangnya.",
      };
  }
}

// ---- meter dan skor
const pinEl = el("meterPin");
let pinFrac = 0;
function applyPin(): void {
  const w = pinEl.parentElement!.clientWidth;
  pinEl.style.transform = `translate(${pinFrac * w}px, -50%)`;
}
function setPin(frac: number): void {
  pinFrac = Math.min(1.04, Math.max(0, frac));
  applyPin();
}

/** Skor naik 0 → nilai akhir (700 ms, easing keluar), pin meluncur dengan overshoot kecil (< 4%). */
function animateScore(d: AnalysisResult, done: () => void): void {
  const final = Math.round(d.prob_fake * 100);
  const target = Math.min(1, Math.max(0, d.prob_fake));
  const num = el("scoreNum");
  if (reduceMotion) {
    num.textContent = String(final);
    setPin(target);
    done();
    return;
  }
  const t0 = performance.now();
  num.textContent = "0";
  setPin(0);
  anims.add((now) => {
    const p = Math.min(1, (now - t0) / 700);
    const ease = 1 - Math.pow(1 - p, 3);
    const back = 1 + 2 * Math.pow(p - 1, 3) + Math.pow(p - 1, 2);
    num.textContent = String(Math.round(final * ease));
    setPin(target * back);
    if (p < 1) return true;
    num.textContent = String(final);
    setPin(target);
    done();
    return false;
  });
  invalidate();
}

// ---- teks verdict: efek ketik hanya visual, teks lengkap selalu ada untuk pembaca layar
function setTitle(text: string, animate: boolean): void {
  const on = el("typedOn");
  const off = el("typedOff");
  el("verdictFull").textContent = text;
  if (!animate || reduceMotion) { on.textContent = text; off.textContent = ""; return; }
  on.textContent = "";
  off.textContent = text;
  const t0 = performance.now();
  const dur = Math.min(500, text.length * 18);
  anims.add((now) => {
    const p = Math.min(1, (now - t0) / dur);
    const n = Math.floor(p * text.length);
    on.textContent = text.slice(0, n);
    off.textContent = text.slice(n);
    return p < 1;
  });
  invalidate();
}

// ---- transisi masuk/keluar memakai kelas, bukan hanya atribut hidden
function leave(node: HTMLElement, token: number): void {
  if (reduceMotion) { node.hidden = true; return; }
  node.classList.add("is-leaving");
  window.setTimeout(() => {
    if (token !== resultToken) return;
    node.hidden = true;
    node.classList.remove("is-leaving");
  }, 200);
}
function enter(node: HTMLElement): void {
  node.hidden = false;
  node.classList.remove("is-leaving");
  if (reduceMotion) return;
  node.classList.remove("fade-in");
  void node.offsetWidth;
  node.classList.add("fade-in");
}

// ---- bunyi "ting" (mati secara bawaan)
const soundToggle = el<HTMLInputElement>("soundToggle");
soundToggle.checked = store.get("sound") === "on";
soundToggle.addEventListener("change", () => store.set("sound", soundToggle.checked ? "on" : null));
function ting(): void {
  const ctx = getCtx();
  if (!ctx) return;
  void ctx.resume();
  const o = ctx.createOscillator();
  const g = ctx.createGain();
  const t = ctx.currentTime;
  o.type = "sine";
  o.frequency.value = 880;
  g.gain.setValueAtTime(0.0001, t);
  g.gain.exponentialRampToValueAtTime(0.06, t + 0.02);
  g.gain.exponentialRampToValueAtTime(0.0001, t + 0.35);
  o.connect(g).connect(ctx.destination);
  o.start(t);
  o.stop(t + 0.4);
}

function startReveal(d: AnalysisResult): void {
  state.revealSpread = reduceMotion ? 0 : Math.min(950, Math.max(0, d.windows.length - 1) * 120);
  revealTotal = state.revealSpread + 260;
  if (reduceMotion) { revealStart = null; state.revealMs = null; }
  else { revealStart = performance.now(); state.revealMs = 0; }
  invalidate();
}

function showResult(d: AnalysisResult): void {
  const token = resultToken;
  const { title, text } = verdictCopy(d);
  resultEl.dataset.verdict = d.verdict;
  setTitle(title, false);
  el("typedOn").textContent = "";
  el("typedOff").textContent = title; // ruang sudah terpesan, teks diketik saat panel masuk
  el("verdictText").textContent = text;
  el("scoreNum").textContent = String(Math.round(d.prob_fake * 100));
  setPin(0);
  el("advice").hidden = d.verdict === "asli";
  renderParts(d);
  el("factDur").textContent = formatTime(d.duration_s) + (d.truncated ? " (5 menit pertama diperiksa)" : "");
  el("factSpeech").textContent = `${fmtNum(d.speech_s)} detik`;
  el("factWin").textContent = `${d.windows.length} bagian`;
  el("factTime").textContent = `${fmtNum(d.elapsed_ms / 1000)} detik`;

  // urutan: gelombang menyala dulu, panel kesimpulan menyusul (tertunda maksimal 600 ms)
  startReveal(d);
  leave(actionsEl, token);
  const delay = reduceMotion ? 0 : Math.min(600, revealTotal);
  window.setTimeout(() => {
    if (token !== resultToken) return;
    resultEl.hidden = false;
    resultEl.classList.remove("is-out");
    void resultEl.offsetWidth;
    resultEl.classList.add("is-in");
    applyPin();
    setTitle(title, true);
    animateScore(d, () => {
      if (token !== resultToken) return;
      el("resultLive").textContent =
        `${title}. ${text} Skor buatan AI: ${Math.round(d.prob_fake * 100)} dari 100.`;
    });
    // getaran hanya boleh setelah pengguna pernah berinteraksi; tanpa itu browser mencatat galat di konsol
    if (navigator.userActivation?.hasBeenActive) {
      try { navigator.vibrate?.(20); } catch { /* tidak didukung */ }
    }
    if (soundToggle.checked) ting();
    window.scrollTo({
      top: strip.getBoundingClientRect().top + window.scrollY - 80,
      behavior: reduceMotion ? "auto" : "smooth",
    });
  }, delay);
}

function reset(): void {
  const token = ++resultToken;
  stopPlaylist();
  hideTip();
  const finish = () => {
    if (token !== resultToken) return;
    state.result = null;
    state.peaks = null;
    state.duration = 0;
    state.revealMs = null;
    revealStart = null;
    lastBuffer = null;
    setFileInfo(null);
    resultEl.hidden = true;
    resultEl.classList.remove("is-in", "is-out");
    el("resultLive").textContent = "";
    enter(actionsEl);
    player.pause();
    player.removeAttribute("src");
    player.load();
    if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
    setStrip("idle");
    hint.textContent = IDLE_HINT;
    showError();
    setStatus();
    invalidate();
    window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
  };
  if (!resultEl.hidden && !reduceMotion) {
    resultEl.classList.remove("is-in");
    resultEl.classList.add("is-out");
    window.setTimeout(finish, 220);
  } else finish();
}

// ================================================================ rekam
const hud = el("recHud");
const hudText = el("hudText");
const ringFg = el("ringFg");
let counting = false;
let countTimer = 0;
let countResolve: ((ok: boolean) => void) | null = null;
let recLevel = 0;

function setHud(mode: "" | "count" | "rec"): void {
  hud.hidden = mode === "";
  hud.dataset.mode = mode;
  if (mode === "rec") { hudText.textContent = "0:00"; ringFg.style.strokeDashoffset = "1"; }
}
function resetRecUi(): void {
  recBtn.setAttribute("aria-pressed", "false");
  recBtn.textContent = "Rekam suara";
  recBtn.style.transform = "";
  recLevel = 0;
  pickLabel.setAttribute("aria-disabled", "false");
  fileInput.disabled = false;
  setHud("");
}

const recorder = new VoiceRecorder(MAX_REC_S, {
  onLevel: (v) => {
    state.liveLevels?.push(v);
    recLevel = Math.max(v, recLevel * 0.8);
    if (!reduceMotion) recBtn.style.transform = `scale(${1 + 0.08 * recLevel})`;
    invalidate();
  },
  onTick: (sec) => {
    recBtn.textContent = `Berhenti merekam (${formatTime(sec)})`;
    hudText.textContent = formatTime(sec);
    ringFg.style.strokeDashoffset = String(1 - Math.min(1, sec / MAX_REC_S));
    setStatus(`Merekam… maksimal ${MAX_REC_S} detik. Bicaralah seperti biasa.`);
  },
  onDone: (file) => {
    state.liveLevels = null;
    resetRecUi();
    setStatus();
    void handleFile(file);
  },
});

/** Hitung mundur 3-2-1. Resolve true bila selesai atau dilewati, false bila dibatalkan. */
function runCountdown(): Promise<boolean> {
  return new Promise((resolve) => {
    counting = true;
    countResolve = resolve;
    let n = 3;
    const show = () => {
      hudText.textContent = String(n);
      hud.classList.remove("pop");
      void hud.offsetWidth;
      hud.classList.add("pop");
      setStatus(`Mulai merekam dalam ${n}… Klik untuk melewati, Esc untuk batal.`);
    };
    show();
    countTimer = window.setInterval(() => {
      n -= 1;
      if (n <= 0) endCountdown(true); else show();
    }, 900);
  });
}
function endCountdown(ok: boolean): void {
  if (!countResolve) return;
  clearInterval(countTimer);
  counting = false;
  const r = countResolve;
  countResolve = null;
  r(ok);
}

async function toggleRecording(): Promise<void> {
  if (counting) { endCountdown(true); return; }
  if (recorder.recording) { recorder.stop(); return; }
  showError();
  stopPlaylist();
  hideTip();
  resultToken++;
  state.result = null;
  state.peaks = null;
  state.revealMs = null;
  revealStart = null;
  lastBuffer = null;
  resultEl.hidden = true;
  resultEl.classList.remove("is-in", "is-out");
  pickLabel.setAttribute("aria-disabled", "true");
  fileInput.disabled = true;
  recBtn.textContent = "Lewati hitung mundur";
  hint.textContent = "";
  setStrip("countdown");
  setHud("count");
  invalidate();
  const ok = await runCountdown();
  if (!ok) {
    resetRecUi();
    setStatus();
    setStrip("idle");
    hint.textContent = IDLE_HINT;
    invalidate();
    return;
  }
  try {
    state.liveLevels = [];
    setStrip("recording");
    setHud("rec");
    recBtn.setAttribute("aria-pressed", "true");
    await recorder.start();
  } catch (e) {
    state.liveLevels = null;
    resetRecUi();
    setStatus();
    setStrip("idle");
    hint.textContent = IDLE_HINT;
    invalidate();
    showError(e instanceof RecorderError ? e.message : "Tidak bisa mulai merekam. Coba lagi atau unggah file.");
  }
}

// ================================================================ event
fileInput.addEventListener("change", () => {
  void handleFile(fileInput.files?.[0]);
  fileInput.value = "";
});
pickLabel.tabIndex = 0;
pickLabel.setAttribute("role", "button");
pickLabel.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  e.preventDefault();
  if (!busy && !recorder.recording && !counting) fileInput.click();
});
themeBtn.addEventListener("click", () => applyTheme(THEME_NEXT[theme], true));
recBtn.addEventListener("click", () => void toggleRecording());
againBtn.addEventListener("click", reset);
playBtn.addEventListener("click", () => { if (playlist) stopPlaylist(true); else startPlaylist(); });

strip.addEventListener("click", (e) => {
  if (counting) { endCountdown(true); return; }
  if (busy || recorder.recording) return;
  if (!state.result || !state.peaks) { fileInput.click(); return; }
  const touch = (e as PointerEvent).pointerType === "touch" || isCoarse();
  stopPlaylist();
  const frac = wave.fractionAt(e.clientX, state.peaks.length);
  if (Number.isFinite(player.duration) && player.duration > 0) {
    player.currentTime = frac * player.duration;
    void player.play();
  }
  if (touch) wave.pulseAt(localX(e.clientX));
  showTip(e.clientX);
  if (touch) tipTimer = window.setTimeout(hideTip, 3000);
});
strip.addEventListener("pointermove", (e) => {
  if (e.pointerType === "touch" || busy || recorder.recording || counting) return;
  if (state.result && state.peaks) showTip(e.clientX);
  else if (!state.peaks) { state.hoverX = localX(e.clientX); invalidate(); }
});
strip.addEventListener("pointerleave", () => { if (!isCoarse()) hideTip(); });
strip.addEventListener("blur", hideTip);
strip.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  e.preventDefault();
  if (counting) { endCountdown(true); return; }
  if (busy || recorder.recording) return;
  if (!state.result) fileInput.click();
  else if (player.paused) void player.play();
  else player.pause();
});
for (const ev of ["dragenter", "dragover"] as const) {
  strip.addEventListener(ev, (e) => {
    e.preventDefault();
    if (!busy && !recorder.recording && !counting) setStrip("drag");
  });
}
strip.addEventListener("dragleave", () => { if (!busy && !counting) setStrip(state.result ? "ready" : "idle"); });
strip.addEventListener("drop", (e) => {
  e.preventDefault();
  if (counting || recorder.recording) return;
  void handleFile(e.dataTransfer?.files[0]);
});

player.addEventListener("play", () => { if (!reduceMotion) ensureGraph(); invalidate(); });
player.addEventListener("pause", () => { if (playlist) stopPlaylist(); invalidate(); });
player.addEventListener("ended", () => { stopPlaylist(); invalidate(); });
player.addEventListener("seeked", invalidate);
player.addEventListener("timeupdate", () => playlistTick(performance.now()));

window.addEventListener("resize", resize);
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  syncThemeColor();
  wave.refreshColors();
  invalidate();
});
reduceMQ.addEventListener("change", (e) => {
  reduceMotion = e.matches;
  wave.motion = !reduceMotion;
  if (reduceMotion) {
    state.revealMs = null;
    revealStart = null;
    stopScan();
    document.getElementById("accTable")?.classList.add("in");
  }
  invalidate();
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { cancelAnimationFrame(raf); raf = 0; } else invalidate();
});
void document.fonts?.ready.then(invalidate);

// ================================================================ pintasan keyboard
const keysDialog = el<HTMLDialogElement>("keysDialog");
const keysToggle = el<HTMLInputElement>("keysToggle");
let shortcutsOn = store.get("shortcuts") !== "off";
keysToggle.checked = shortcutsOn;
keysToggle.addEventListener("change", () => {
  shortcutsOn = keysToggle.checked;
  store.set("shortcuts", shortcutsOn ? null : "off");
});
el("keysBtn").addEventListener("click", () => keysDialog.showModal());

document.addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
  if (e.key === "Escape") { if (counting) endCountdown(false); return; }
  const t = e.target as HTMLElement;
  if (t.closest("input, textarea, select, dialog, [contenteditable]")) return;
  if (e.key === "?") { e.preventDefault(); keysDialog.showModal(); return; }
  if (!shortcutsOn) return;

  const key = e.key.toLowerCase();
  const hasAudio = !resultEl.hidden && !!player.getAttribute("src");
  if (key === "u") {
    if (!busy && !recorder.recording && !counting) { e.preventDefault(); fileInput.click(); }
  } else if (key === "r") {
    if (!busy) { e.preventDefault(); void toggleRecording(); }
  } else if (e.key === " ") {
    // tombol, tautan, ringkasan, dan pemutar sudah menangani Spasi sendiri
    if (!hasAudio || t.closest("button, a, summary, audio, [role=button]")) return;
    e.preventDefault();
    if (player.paused) void player.play(); else player.pause();
  } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    if (!hasAudio || t.closest("audio, summary")) return;
    e.preventDefault();
    stopPlaylist();
    const dur = Number.isFinite(player.duration) ? player.duration : Infinity;
    player.currentTime = Math.max(0, Math.min(dur, player.currentTime + (e.key === "ArrowLeft" ? -5 : 5)));
  }
});

// ================================================================ cara kerja interaktif
const PIPE_TEXT: Record<string, string> = {
  audio: "Unggah voice note atau rekaman suara.",
  khz: "Rekamanmu diubah menjadi 16 kHz dan bagian heningnya dipotong.",
  potong: "Rekaman dipecah menjadi potongan 4 detik yang saling tumpang tindih.",
  model: "Setiap potongan diperiksa oleh model CNN-BiLSTM yang mempelajari pola spektrum suara asli dan suara sintetis.",
  gabung: "Hasil semua potongan digabung menjadi satu kesimpulan.",
};
const demoBars = el("demoBars");
for (let i = 0; i < 40; i++) {
  const b = document.createElement("i");
  b.style.height = `${18 + Math.round(Math.abs(Math.sin(i * 0.55) * Math.sin(i * 0.17 + 1)) * 70)}%`;
  demoBars.append(b);
}
const pipeNodes = document.querySelectorAll<HTMLButtonElement>(".pipe-node");
for (const node of pipeNodes) {
  node.addEventListener("click", () => {
    const step = node.dataset.step ?? "";
    for (const n of pipeNodes) n.setAttribute("aria-expanded", String(n === node));
    el("pipeText").textContent = PIPE_TEXT[step] ?? "";
    el("pipeDemo").hidden = step !== "potong";
  });
}

// bar akurasi terisi sekali saat masuk layar
{
  const eer = el("accTable");
  if ("IntersectionObserver" in window && !reduceMotion) {
    const io = new IntersectionObserver((entries) => {
      if (entries.some((en) => en.isIntersecting)) { eer.classList.add("in"); io.disconnect(); }
    }, { threshold: 0.4 });
    io.observe(eer);
  } else eer.classList.add("in");
}

// penanda aktif untuk tautan "Cara kerja" dan header yang menyusut saat discroll
{
  const link = document.querySelector<HTMLAnchorElement>('.nav-link[href="#cara-kerja"]')!;
  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => {
      for (const en of entries) {
        if (en.isIntersecting) link.setAttribute("aria-current", "true"); else link.removeAttribute("aria-current");
      }
    }, { rootMargin: "-72px 0px -45% 0px" }).observe(el("cara-kerja"));
  }
  const onScroll = () => document.documentElement.classList.toggle("scrolled", window.scrollY > 8);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
}

// ================================================================ mulai
hint.textContent = IDLE_HINT;
applyTheme(theme, false);
resize();
