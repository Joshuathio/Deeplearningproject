// Tipe dan pemanggilan API backend FastAPI (app.py).

export type Verdict = "asli" | "ragu" | "palsu";

export interface AnalysisWindow {
  start: number;        // detik, pada audio asli
  end: number;
  prob_fake: number;    // 0..1, sudah dikalibrasi (0,5 = ambang EER)
  verdict: Verdict;
}

export interface AnalysisResult {
  verdict: Verdict;
  prob_fake: number;
  windows: AnalysisWindow[];
  duration_s: number;
  speech_s: number;
  truncated: boolean;
  elapsed_ms: number;
}

export class ApiError extends Error {}

export async function analyzeAudio(file: File): Promise<AnalysisResult> {
  const fd = new FormData();
  fd.append("file", file, file.name || "rekaman.webm");
  let res: Response;
  try {
    res = await fetch("/api/analyze", { method: "POST", body: fd });
  } catch {
    throw new ApiError("Tidak tersambung ke server. Pastikan aplikasi masih berjalan, lalu coba lagi.");
  }
  const data: unknown = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = (data as { error?: string }).error;
    throw new ApiError(msg || "Server tidak bisa memeriksa file ini. Coba file lain.");
  }
  return data as AnalysisResult;
}
