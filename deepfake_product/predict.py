"""Tahap 4: memprediksi file audio apa saja (wav, mp3, m4a, ogg/opus WhatsApp, flac, ...).

Fungsi yang sama (common.score_audio) nanti dipanggil oleh backend web.

Contoh:
  python predict.py --package runs/lcnn_none/model_package.pt rekaman1.wav voice_note.opus
"""
import argparse
import json

import torch

import common


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--package", required=True)
    ap.add_argument("--json", action="store_true", help="tampilkan hasil lengkap dalam JSON")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, pkg = common.load_package(args.package, device)
    for f in args.files:
        y, sr = common.load_audio_file(f)
        r = common.score_audio(model, y, sr, pkg["threshold_logit"], device)
        if args.json:
            print(json.dumps({"file": f, **r}, ensure_ascii=False))
        else:
            print(f"{f}: {r['label'].upper()} | kemungkinan buatan AI {r['prob_fake'] * 100:.1f}% "
                  f"| durasi {r['duration_s']} s, {r['n_windows']} jendela")


if __name__ == "__main__":
    main()
