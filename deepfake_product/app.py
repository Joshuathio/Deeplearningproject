"""Backend aplikasi web deteksi suara deepfake.

Menjalankan:
  python -m uvicorn app:app --host 127.0.0.1 --port 8000
lalu buka http://127.0.0.1:8000

Model yang dipakai diatur lewat variabel lingkungan MODEL_PATH (default models/model_package.pt).
Audio yang diunggah hanya diproses di memori dan tidak disimpan.
"""
import json
import os
import time

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import common

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(HERE, "models", "model_package.pt"))
CARD_PATH = os.path.join(os.path.dirname(MODEL_PATH), "model_card.json")
MAX_BYTES = 25 * 1024 * 1024      # batas ukuran file unggahan
MAX_SECONDS = 300                 # audio lebih panjang dari ini hanya dianalisis 5 menit pertama
MIN_SPEECH_S = 1.0

# Ambang tampilan. Skor sudah dikalibrasi sehingga 0,5 = ambang EER dari data validation.
SURE_REAL, SURE_FAKE = 0.3, 0.7

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
DEVICE = "cuda" if torch.cuda.is_available() and os.environ.get("USE_GPU") == "1" else "cpu"
MODEL, PKG = common.load_package(MODEL_PATH, DEVICE)
CARD = json.load(open(CARD_PATH, encoding="utf-8")) if os.path.exists(CARD_PATH) else {}

app = FastAPI(title="Deteksi suara buatan AI", docs_url=None, redoc_url=None)


def verdict(p):
    if p >= SURE_FAKE:
        return "palsu"
    if p <= SURE_REAL:
        return "asli"
    return "ragu"


@app.get("/api/info")
def info():
    return {
        "model": PKG["model_name"],
        "run": PKG["info"].get("run"),
        "languages": PKG["info"].get("languages", []),
        "thresholds": {"asli": SURE_REAL, "palsu": SURE_FAKE},
        "card": CARD,
    }


@app.post("/api/analyze")
def analyze(file: UploadFile = File(...)):
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "File lebih dari 25 MB. Potong rekamannya atau kirim versi yang lebih pendek.")
    if not raw:
        raise HTTPException(400, "File kosong. Pilih file audio lain.")
    t0 = time.perf_counter()
    try:
        y, sr = common.decode_bytes(raw)
    except Exception:
        raise HTTPException(415, "Format file tidak bisa dibaca. Gunakan WAV, MP3, M4A, OGG/Opus, atau FLAC.")
    if y.size == 0:
        raise HTTPException(400, "File tidak berisi audio.")
    full_dur = len(y) / sr
    truncated = full_dur > MAX_SECONDS
    y = y[: int(MAX_SECONDS * sr)]
    if float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) < 1e-4:
        raise HTTPException(422, "Tidak ada suara yang terdengar di rekaman ini. Coba rekam ulang lebih dekat ke mikrofon.")
    r = common.score_audio(MODEL, y, sr, PKG["threshold_logit"], DEVICE)
    if r["duration_s"] < MIN_SPEECH_S:
        raise HTTPException(422, "Suaranya terlalu pendek. Butuh minimal 1 detik orang berbicara.")
    for w in r["windows"]:
        w["verdict"] = verdict(w["prob_fake"])
    return {
        "verdict": verdict(r["prob_fake"]),
        "prob_fake": round(r["prob_fake"], 4),
        "windows": r["windows"],
        "duration_s": round(full_dur, 2),
        "speech_s": r["duration_s"],
        "truncated": truncated,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000),
    }


@app.exception_handler(HTTPException)
def http_error(_, exc):
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


WEB = os.path.join(HERE, "web")
app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
def index():
    return FileResponse(os.path.join(WEB, "index.html"))
