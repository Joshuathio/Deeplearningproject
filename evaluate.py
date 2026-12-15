"""Tahap 3: menguji model_package.pt pada data test bersih dan data test yang dikompresi.

Kompresi meniru kondisi nyata pengguna aplikasi: voice note WhatsApp (Opus), MP3, dan telepon (AMR).
Ambang keputusan tetap memakai ambang dari data validation yang tersimpan di paket model.

Contoh:
  python evaluate.py --package runs/lcnn_none/model_package.pt --data data_full
  python evaluate.py --package runs/lcnn_codec/model_package.pt --data data_full --max-per-cell 1000
"""
import argparse
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader

import common
from train import ShardDataset, load_meta, metrics_report, run_inference, stratified_cap, worker_init


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True)
    ap.add_argument("--data", default="data_full")
    ap.add_argument("--codecs", nargs="*", default=["opus", "mp3", "amr"])
    ap.add_argument("--max-per-cell", type=int, default=1000,
                    help="klip test per (bahasa, label) untuk uji kompresi (ffmpeg lambat). 0 = semua")
    ap.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--out", default=None, help="file JSON hasil (default di samping paket model)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, pkg = common.load_package(args.package, device)
    thr = pkg["threshold_logit"]
    langs = pkg["info"].get("languages")
    te = load_meta(os.path.abspath(args.data), langs)
    te = stratified_cap(te[te.split == "test"].reset_index(drop=True), args.max_per_cell, 0)
    print(f"Model {pkg['model_name']} | {len(te):,} klip test | device {device}")

    codecs = common.available_codecs(args.codecs)
    missing = set(args.codecs) - set(codecs)
    if missing:
        print("Codec tidak tersedia di ffmpeg, dilewati:", sorted(missing))

    results = {}
    for cond in ["bersih"] + codecs:
        ds = ShardDataset(te, os.path.abspath(args.data), codecs=[] if cond == "bersih" else [cond],
                          codec_prob=0.0 if cond == "bersih" else 1.0)
        dl = DataLoader(ds, batch_size=64, num_workers=args.workers, worker_init_fn=worker_init)
        s, _, _ = run_inference(model, dl, device)
        r = metrics_report(te, s, thr)
        results[cond] = r
        print(f"{cond:>7}: EER {r['eer'] * 100:5.2f}% | akurasi {r['acc'] * 100:5.2f}% | "
              f"asli dituduh palsu {r['bonafide_fpr'] * 100:5.1f}% | palsu terdeteksi {r['recall'] * 100:5.1f}%")

    rows = [{"kondisi": c, "bahasa": l, "EER (%)": round(v["eer"] * 100, 2), "akurasi (%)": round(v["acc"] * 100, 2)}
            for c, r in results.items() for l, v in r["per_language"].items()]
    print("\nPer bahasa:")
    print(pd.DataFrame(rows).pivot(index="bahasa", columns="kondisi", values="EER (%)").to_string())
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.package)), "eval_codec.json")
    common.dump_json({"package": args.package, "n": len(te), "results": results}, out)
    print("\nTersimpan:", out)


if __name__ == "__main__":
    main()
