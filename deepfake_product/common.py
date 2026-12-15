"""Bagian yang dipakai bersama oleh training, evaluasi, prediksi, dan backend web.

Preprocessing dan arsitektur model WAJIB sama antara training dan aplikasi web,
karena itu semuanya ada di satu file ini.
"""
import io
import json
import os
import subprocess

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

SR = 16000            # sample rate yang dipakai semua model
CLIP_SEC = 4.0        # panjang input model
TRAIN_STORE_SEC = 6.0 # klip train disimpan 6 detik lalu dipotong acak 4 detik saat training
CLIP_LEN = int(SR * CLIP_SEC)
TARGET_RMS = 0.1
TRIM_DB = 30


# ----------------------------------------------------------------------------------------------
# Audio
# ----------------------------------------------------------------------------------------------
def decode_bytes(raw):
    """Bytes audio (FLAC/WAV/MP3/OGG/...) -> (float32 mono, sr)."""
    try:
        y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
        return y.mean(1), sr
    except Exception:
        pass
    try:
        y, sr = librosa.load(io.BytesIO(raw), sr=None, mono=True)
        return y.astype(np.float32), sr
    except Exception:
        pass
    # cadangan terakhir: ffmpeg (untuk format seperti m4a/opus/amr dari aplikasi pesan)
    out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ac", "1", "-ar", str(SR), "pipe:1"],
                         input=raw, capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).copy(), SR


def load_audio_file(path):
    with open(path, "rb") as f:
        return decode_bytes(f.read())


def clean_audio(y, sr, return_offset=False):
    """Mono 16 kHz, potong hening di awal/akhir, normalisasi RMS. Mengembalikan float32.

    return_offset=True juga mengembalikan posisi awal suara (detik) setelah hening dipotong,
    dipakai aplikasi web untuk mencocokkan segmen dengan gelombang audio asli.
    """
    y = np.asarray(y, dtype=np.float32)
    if y.ndim > 1:
        y = y.mean(-1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    offset = 0
    yt, idx = librosa.effects.trim(y, top_db=TRIM_DB)
    if len(yt) >= int(0.5 * SR):
        y, offset = yt, int(idx[0])
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-8
    y = np.clip(y * (TARGET_RMS / rms), -1.0, 1.0).astype(np.float32)
    return (y, offset / SR) if return_offset else y


def fix_length(y, n, center=True):
    """Potong (di tengah) atau ulang (repeat padding) sampai panjang n."""
    if len(y) >= n:
        s = (len(y) - n) // 2 if center else 0
        return y[s:s + n]
    reps = int(np.ceil(n / max(len(y), 1)))
    return np.tile(y, reps)[:n]


def make_windows(y, win=CLIP_LEN, hop=None, max_windows=30, return_starts=False):
    """Audio panjang dipecah menjadi beberapa jendela 4 detik (overlap 50%) untuk prediksi."""
    hop = hop or win // 2
    if len(y) <= win:
        out, starts = np.stack([fix_length(y, win)]), [0]
    else:
        starts = list(range(0, len(y) - win + 1, hop))
        if starts[-1] != len(y) - win:
            starts.append(len(y) - win)
        if len(starts) > max_windows:
            starts = [starts[i] for i in np.linspace(0, len(starts) - 1, max_windows).round().astype(int)]
        out = np.stack([y[s:s + win] for s in starts])
    return (out, starts) if return_starts else out


CODECS = {   # meniru kompresi aplikasi pesan dan telepon
    "mp3": ["-c:a", "libmp3lame", "-b:a", "32k", "-f", "mp3"],
    "opus": ["-c:a", "libopus", "-b:a", "16k", "-f", "ogg"],          # mirip voice note WhatsApp
    "amr": ["-ar", "8000", "-c:a", "libopencore_amrnb", "-b:a", "12.2k", "-f", "amr"],   # mirip telepon
}


def codec_roundtrip(y, codec):
    """Encode lalu decode ulang dengan ffmpeg. Panjang output disamakan dengan input."""
    args = CODECS[codec]
    enc = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "pipe:0", *args, "pipe:1"],
                         input=np.asarray(y, np.float32).tobytes(), capture_output=True, check=True).stdout
    dec = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", "pipe:0", "-f", "f32le", "-ar", str(SR), "-ac", "1", "pipe:1"],
                         input=enc, capture_output=True, check=True).stdout
    z = np.frombuffer(dec, np.float32)
    return np.pad(z, (0, max(0, len(y) - len(z))))[:len(y)].astype(np.float32)


def available_codecs(wanted=None):
    ok = []
    test = (np.random.default_rng(0).standard_normal(SR) * 0.1).astype(np.float32)
    for name in (wanted or CODECS):
        try:
            codec_roundtrip(test, name)
            ok.append(name)
        except Exception:
            pass
    return ok


def to_int16(y):
    return np.round(np.clip(y, -1, 1) * 32767).astype(np.int16)


def from_int16(x):
    return np.asarray(x, dtype=np.float32) / 32767.0


# ----------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------
class LogMel(nn.Module):
    """Log-mel spectrogram (80 mel, jendela 25 ms, hop 10 ms) dengan normalisasi per klip."""
    def __init__(self, n_mels=80, n_fft=512, win_length=400, hop_length=160):
        super().__init__()
        self.n_fft, self.hop, self.win = n_fft, hop_length, win_length
        fb = librosa.filters.mel(sr=SR, n_fft=n_fft, n_mels=n_mels, fmin=20, fmax=7600, htk=True, norm=None)
        self.register_buffer("fb", torch.tensor(fb, dtype=torch.float32))
        self.register_buffer("window", torch.hann_window(win_length))

    def forward(self, x):
        with torch.autocast(device_type="cuda" if x.is_cuda else "cpu", enabled=False):
            spec = torch.stft(x.float(), n_fft=self.n_fft, hop_length=self.hop, win_length=self.win, window=self.window,
                              center=True, pad_mode="reflect", return_complex=True).abs().pow(2)
            m = torch.log(torch.matmul(self.fb, spec) + 1e-6)
            m = (m - m.mean((-2, -1), keepdim=True)) / (m.std((-2, -1), keepdim=True) + 1e-5)
        return m.unsqueeze(1)


class MFM(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return torch.max(a, b)


def mfm_conv(cin, cout, k):
    return nn.Sequential(nn.Conv2d(cin, cout * 2, k, padding=k // 2), MFM())


class LCNN(nn.Module):
    """LCNN (Lavrentyeva et al., 2017), sama persis dengan Baseline di laporan progres."""
    def __init__(self):
        super().__init__()
        self.front = LogMel()
        self.body = nn.Sequential(
            mfm_conv(1, 32, 5), nn.MaxPool2d(2),
            mfm_conv(32, 32, 1), nn.BatchNorm2d(32), mfm_conv(32, 48, 3), nn.MaxPool2d(2), nn.BatchNorm2d(48),
            mfm_conv(48, 48, 1), nn.BatchNorm2d(48), mfm_conv(48, 64, 3), nn.MaxPool2d(2),
            mfm_conv(64, 64, 1), nn.BatchNorm2d(64), mfm_conv(64, 32, 3), nn.BatchNorm2d(32),
            mfm_conv(32, 32, 1), nn.BatchNorm2d(32), mfm_conv(32, 32, 3), nn.MaxPool2d(2),
        )
        self.drop = nn.Dropout(0.5)
        self.fc1 = nn.Linear(64, 160)
        self.mfm = MFM()
        self.bn = nn.BatchNorm1d(80)
        self.fc2 = nn.Linear(80, 1)

    def forward(self, x):
        h = self.body(self.front(x)).mean(2)
        h = torch.cat([h.mean(-1), h.std(-1)], 1)
        h = self.bn(self.mfm(self.fc1(self.drop(h))))
        return self.fc2(h).squeeze(-1)


class CNNBiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.front = LogMel()

        def block(cin, cout, pool):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(), nn.MaxPool2d(pool))
        self.cnn = nn.Sequential(block(1, 32, (2, 2)), block(32, 64, (2, 2)), block(64, 128, (2, 1)))
        self.proj = nn.Linear(128 * 10, 256)
        self.lstm = nn.LSTM(256, 128, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1))

    def forward(self, x):
        h = self.cnn(self.front(x))
        b, c, f, t = h.shape
        h = self.proj(h.permute(0, 3, 1, 2).reshape(b, t, c * f))
        h, _ = self.lstm(h)
        h = torch.cat([h.mean(1), h.amax(1)], 1)
        return self.head(h).squeeze(-1)


W2V2_NAME = "facebook/wav2vec2-xls-r-300m"


class W2V2Classifier(nn.Module):
    """wav2vec 2.0 XLS-R. freeze: 'frozen' (hanya head), 'top6' (6 layer teratas ikut dilatih), 'full'."""
    def __init__(self, freeze="top6", name=None, pretrained=True):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2Model
        name = name or W2V2_NAME
        self.enc = Wav2Vec2Model.from_pretrained(name) if pretrained else Wav2Vec2Model(Wav2Vec2Config.from_pretrained(name))
        self.freeze = freeze
        self.enc.config.mask_time_prob = 0.0
        H = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Linear(H, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 1))
        for p in self.enc.parameters():
            p.requires_grad = freeze != "frozen"
        if freeze in ("top6", "full"):
            for p in self.enc.feature_extractor.parameters():
                p.requires_grad = False
        if freeze == "top6":
            for layer in self.enc.encoder.layers[:-6]:
                for p in layer.parameters():
                    p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        if self.freeze == "frozen":
            self.enc.eval()
        return self

    def forward(self, x):
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-5)
        if self.freeze == "frozen":
            with torch.no_grad():
                h = self.enc(x).last_hidden_state
        else:
            h = self.enc(x).last_hidden_state
        return self.head(h.mean(1).float()).squeeze(-1)


MODELS = ["lcnn", "cnn_bilstm", "w2v2_frozen", "w2v2_top6", "w2v2_full"]


def build_model(name, pretrained=True, w2v2_name=None):
    if name == "lcnn":
        return LCNN()
    if name == "cnn_bilstm":
        return CNNBiLSTM()
    if name.startswith("w2v2_"):
        return W2V2Classifier(freeze=name.split("_", 1)[1], name=w2v2_name, pretrained=pretrained)
    raise ValueError(f"Model tidak dikenal: {name}. Pilihan: {MODELS}")


def count_params(m):
    return sum(p.numel() for p in m.parameters()), sum(p.numel() for p in m.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------------------------
# Paket model untuk aplikasi
# ----------------------------------------------------------------------------------------------
def save_package(path, model, model_name, threshold, extra=None, w2v2_name=None):
    torch.save({
        "model_name": model_name,
        "w2v2_name": w2v2_name,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "threshold_logit": float(threshold),
        "sr": SR, "clip_sec": CLIP_SEC, "target_rms": TARGET_RMS, "trim_db": TRIM_DB,
        "info": extra or {},
    }, path)


def load_package(path, device="cpu"):
    pkg = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(pkg["model_name"], pretrained=False, w2v2_name=pkg.get("w2v2_name"))
    model.load_state_dict(pkg["state_dict"])
    model.to(device).eval()
    return model, pkg


@torch.no_grad()
def score_audio(model, y, sr, threshold_logit=0.0, device="cpu", batch=16):
    """Audio mentah -> skor. Dipakai predict.py dan backend web.

    Mengembalikan dict: prob_fake (0..1), label, skor per jendela beserta waktunya, dan durasi.
    Probabilitas digeser agar ambang EER dari data validation = 0,5.
    """
    y, offset = clean_audio(y, sr, return_offset=True)
    win, starts = make_windows(y, return_starts=True)
    logits = []
    for i in range(0, len(win), batch):
        x = torch.from_numpy(win[i:i + batch]).to(device)
        logits.append(model(x).float().cpu())
    logits = torch.cat(logits)
    shifted = logits - threshold_logit
    prob_windows = torch.sigmoid(shifted).numpy()
    prob = float(torch.sigmoid(shifted.mean()))
    dur = len(y) / SR
    return {
        "prob_fake": prob,
        "label": "palsu" if prob >= 0.5 else "asli",
        "prob_windows": [round(float(p), 4) for p in prob_windows],
        "windows": [{"start": round(offset + s / SR, 3), "end": round(offset + min(s / SR + CLIP_SEC, dur), 3),
                     "prob_fake": round(float(p), 4)} for s, p in zip(starts, prob_windows)],
        "speech_offset_s": round(offset, 3),
        "duration_s": round(dur, 2),
        "n_windows": len(win),
    }


def dump_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
