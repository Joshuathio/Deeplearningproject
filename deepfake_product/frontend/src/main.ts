import "./style.css";
import { analyzeAudio, type AnalysisResult } from "./api";
import { VoiceRecorder, RecorderError } from "./recorder";
import { Waveform, computePeaks, formatTime, type WaveState } from "./waveform";

const MAX_BYTES = 25 * 1024 * 1024;
const MAX_REC_S = 60;
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const IDLE_HINT = window.matchMedia("(pointer: coarse)").matches
  ? "Ketuk di sini untuk memilih file audio"
  : "Tarik file audio ke sini, atau klik untuk memilih";

function el<T extends HTMLElement = HTMLElement>(id: string): T {
  const node = document.getElementById(id);
  if (!node) throw new Error(`Elemen #${id} tidak ditemukan`);
  return node as T;
}

const strip = el("strip");
const hint = el("stripHint");
const fileInput = el<HTMLInputElement>("fileInput");
const recBtn = el<HTMLButtonElement>("recBtn");
const againBtn = el<HTMLButtonElement>("againBtn");
const statusEl = el("status");
const errorEl = el("error");
const resultEl = el("result");
const player = el<HTMLAudioElement>("player");
const pickLabel = document.querySelector<HTMLLabelElement>('label[for="fileInput"]')!;
const actionsEl = document.querySelector<HTMLElement>(".actions")!;
const wave = new Waveform(el<HTMLCanvasElement>("wave"));

type StripState = "idle" | "drag" | "busy" | "ready" | "recording";

const state: WaveState = { peaks: null, duration: 0, result: null, sweep: 1, liveLevels: null, playhead: null };
let lastBuffer: AudioBuffer | null = null;
let objectUrl: string | null = null;
let busy = false;

const fmtNum = (n: number) => n.toLocaleString("id-ID", { maximumFractionDigits: 1 });
const setStrip = (s: StripState) => { strip.dataset.state = s; };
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

function draw(): void {
  state.playhead = state.result && (player.currentTime > 0 || !player.paused) ? player.currentTime : null;
  wave.draw(state);
}

function resize(): void {
  wave.resize();
  if (lastBuffer) state.peaks = computePeaks(lastBuffer, wave.barCount());
  draw();
}

function animateSweep(): void {
  if (reduceMotion) { state.sweep = 1; draw(); return; }
  const t0 = performance.now();
  state.sweep = 0;
  const step = (now: number) => {
    state.sweep = Math.min(1, (now - t0) / 900);
    draw();
    if (state.sweep < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ---------------------------------------------------------------- alur utama
async function handleFile(file: File | undefined): Promise<void> {
  if (!file || busy) return;
  showError();
  if (file.size > MAX_BYTES) {
    showError("File lebih dari 25 MB. Potong rekamannya atau kirim versi yang lebih pendek.");
    return;
  }
  state.result = null;
  state.sweep = 1;
  resultEl.hidden = true;
  actionsEl.hidden = false;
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
  } catch {
    lastBuffer = null; // format yang tidak bisa dibaca browser (misalnya AMR) tetap dikirim ke server
  }
  draw();

  setStatus("Memeriksa rekaman…");
  try {
    const data = await analyzeAudio(file);
    state.result = data;
    if (!state.peaks) {
      state.duration = data.duration_s;
      state.peaks = new Float32Array(wave.barCount()).fill(0.5);
    }
    showResult(data);
    setStatus();
    setStrip("ready");
    hint.textContent = "";
    animateSweep();
  } catch (e) {
    showError(e instanceof Error ? e.message : String(e));
    setStatus();
    setStrip("idle");
    hint.textContent = IDLE_HINT;
    state.peaks = null;
    lastBuffer = null;
    draw();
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

function showResult(d: AnalysisResult): void {
  const { title, text } = verdictCopy(d);
  resultEl.dataset.verdict = d.verdict;
  el("verdictTitle").textContent = title;
  el("verdictText").textContent = text;
  el("meterPin").style.left = `${Math.min(100, Math.max(0, d.prob_fake * 100))}%`;
  el("meterValue").textContent =
    `Skor buatan AI: ${Math.round(d.prob_fake * 100)} dari 100. Di bawah 30 dianggap suara orang, di atas 70 dianggap buatan AI.`;
  el("advice").hidden = d.verdict === "asli";
  el("factDur").textContent = formatTime(d.duration_s) + (d.truncated ? " (5 menit pertama diperiksa)" : "");
  el("factSpeech").textContent = `${fmtNum(d.speech_s)} detik`;
  el("factWin").textContent = `${d.windows.length} bagian`;
  el("factTime").textContent = `${fmtNum(d.elapsed_ms / 1000)} detik`;
  resultEl.hidden = false;
  actionsEl.hidden = true;
  window.scrollTo({
    top: strip.getBoundingClientRect().top + window.scrollY - 16,
    behavior: reduceMotion ? "auto" : "smooth",
  });
}

function reset(): void {
  state.result = null;
  state.peaks = null;
  state.duration = 0;
  lastBuffer = null;
  resultEl.hidden = true;
  actionsEl.hidden = false;
  player.pause();
  player.removeAttribute("src");
  player.load();
  if (objectUrl) { URL.revokeObjectURL(objectUrl); objectUrl = null; }
  setStrip("idle");
  hint.textContent = IDLE_HINT;
  showError();
  setStatus();
  draw();
  window.scrollTo({ top: 0, behavior: reduceMotion ? "auto" : "smooth" });
}

// ---------------------------------------------------------------- rekam
const recorder = new VoiceRecorder(MAX_REC_S, {
  onLevel: (v) => { state.liveLevels?.push(v); draw(); },
  onTick: (sec) => {
    recBtn.textContent = `Berhenti merekam (${formatTime(sec)})`;
    setStatus(`Merekam… maksimal ${MAX_REC_S} detik. Bicaralah seperti biasa.`);
  },
  onDone: (file) => {
    state.liveLevels = null;
    recBtn.setAttribute("aria-pressed", "false");
    recBtn.textContent = "Rekam suara";
    pickLabel.setAttribute("aria-disabled", "false");
    fileInput.disabled = false;
    setStatus();
    void handleFile(file);
  },
});

async function toggleRecording(): Promise<void> {
  if (recorder.recording) { recorder.stop(); return; }
  showError();
  state.result = null;
  state.peaks = null;
  lastBuffer = null;
  resultEl.hidden = true;
  try {
    state.liveLevels = [];
    setStrip("recording");
    hint.textContent = "";
    recBtn.setAttribute("aria-pressed", "true");
    pickLabel.setAttribute("aria-disabled", "true");
    fileInput.disabled = true;
    await recorder.start();
  } catch (e) {
    state.liveLevels = null;
    recBtn.setAttribute("aria-pressed", "false");
    recBtn.textContent = "Rekam suara";
    pickLabel.setAttribute("aria-disabled", "false");
    fileInput.disabled = false;
    setStrip("idle");
    hint.textContent = IDLE_HINT;
    draw();
    showError(e instanceof RecorderError ? e.message : "Tidak bisa mulai merekam. Coba lagi atau unggah file.");
  }
}

// ---------------------------------------------------------------- event
fileInput.addEventListener("change", () => {
  void handleFile(fileInput.files?.[0]);
  fileInput.value = "";
});
recBtn.addEventListener("click", () => void toggleRecording());
againBtn.addEventListener("click", reset);

strip.addEventListener("click", (e) => {
  if (busy || recorder.recording) return;
  if (!state.result || !state.peaks) { fileInput.click(); return; }
  const frac = wave.fractionAt(e.clientX, state.peaks.length);
  if (Number.isFinite(player.duration) && player.duration > 0) {
    player.currentTime = frac * player.duration;
    void player.play();
  }
});
strip.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  e.preventDefault();
  if (busy || recorder.recording) return;
  if (!state.result) fileInput.click();
  else if (player.paused) void player.play();
  else player.pause();
});
for (const ev of ["dragenter", "dragover"] as const) {
  strip.addEventListener(ev, (e) => {
    e.preventDefault();
    if (!busy) setStrip("drag");
  });
}
strip.addEventListener("dragleave", () => { if (!busy) setStrip(state.result ? "ready" : "idle"); });
strip.addEventListener("drop", (e) => {
  e.preventDefault();
  void handleFile(e.dataTransfer?.files[0]);
});

let playRaf = 0;
const followPlay = () => {
  draw();
  if (!player.paused) playRaf = requestAnimationFrame(followPlay);
};
player.addEventListener("play", () => { cancelAnimationFrame(playRaf); followPlay(); });
player.addEventListener("pause", draw);
player.addEventListener("seeked", draw);

window.addEventListener("resize", resize);
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
void document.fonts?.ready.then(draw);
hint.textContent = IDLE_HINT;
resize();
