"""Tahap 1: menyiapkan SELURUH data SEA-Spoof untuk training model final.

Alur:
  1. Membaca metadata semua file parquet (tanpa audio) dan membuat indeks.
  2. Memilih bahasa, memakai split resmi, membuang klip train yang kalimatnya ada di validation/test.
  3. Mengunduh file parquet satu per satu, memproses audionya (mono 16 kHz, trim, RMS, 6 s train / 4 s val-test),
     lalu menyimpannya sebagai shard .npy int16. File parquet mentah bisa langsung dihapus (--delete-raw).
  4. Bisa dilanjutkan bila terputus: file yang sudah selesai dilewati.

Contoh:
  python prepare_data.py --out data_full --delete-raw
  python prepare_data.py --out data_full --langs id ms --max-per-cell 20000   # versi lebih kecil
"""
import argparse
import fnmatch
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import common

REPO_ID = "Jack-ppkdczgx/SEA-Spoof"

LANG_ALIASES = {
    "id": ["id", "ind", "indonesian", "indonesia", "bahasa_indonesia", "idn"],
    "ms": ["ms", "msa", "zlm", "malay", "melayu"],
    "th": ["th", "tha", "thai"],
    "vi": ["vi", "vie", "vietnamese"],
    "hi": ["hi", "hin", "hindi"],
    "ta": ["ta", "tam", "tamil"],
    "en": ["en", "eng", "english"],
}
SPLIT_MAP = {"train": "train", "training": "train", "dev": "validation", "val": "validation", "valid": "validation",
             "validation": "validation", "development": "validation", "test": "test", "eval": "test", "evaluation": "test"}
GUESS_KEYS = {   # urutan sama dengan notebook eksperimen awal, supaya kolom yang dipilih juga sama
    "label": ["label", "is_spoof", "spoof", "bonafide", "target", "class", "key"],
    "language": ["language", "lang", "locale"],
    "generator": ["system", "generator", "attack", "tts", "model", "method", "source"],
    "text": ["transcript", "transcription", "sentence", "text"],
    "split": ["split", "subset", "partition"],
    "speaker": ["speaker", "spk", "client"],
}


# ----------------------------------------------------------------------------------------------
def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def norm_lang(v):
    s = str(v).strip().lower().replace(" ", "_").replace("-", "_")
    for code, al in LANG_ALIASES.items():
        if s in al:
            return code
    return s


def to_spoof(v):
    s = str(v).strip().lower()
    if s in ("1", "true"):
        return 1
    if s in ("0", "false"):
        return 0
    if any(k in s for k in ("spoof", "fake", "synth", "deepfake", "generated", "tts")):
        return 1
    if any(k in s for k in ("bona", "real", "genuine", "human", "original")):
        return 0
    raise ValueError(f"Label '{v}' tidak dikenali. Tentukan kolom label dengan --cols label=<nama_kolom>.")


def guess_cols(columns, overrides):
    found, used = {}, set()
    for key in ["label", "language", "generator", "text", "split", "speaker"]:
        if key in overrides:
            found[key] = overrides[key]; used.add(overrides[key]); continue
        for k in GUESS_KEYS[key]:
            hit = [c for c in columns if c not in used and k in c.lower()]
            if hit:
                found[key] = hit[0]; used.add(hit[0]); break
    return found


# ----------------------------------------------------------------------------------------------
# Sumber data: Hugging Face atau folder lokal berisi file parquet
# ----------------------------------------------------------------------------------------------
class Source:
    def __init__(self, repo_id, local_repo, raw_dir):
        self.repo_id, self.local_repo, self.raw_dir = repo_id, local_repo, raw_dir
        if local_repo:
            import fsspec
            self.fs = fsspec.filesystem("file")
            self.root = os.path.abspath(local_repo)
        else:
            from huggingface_hub import HfFileSystem
            try:
                from huggingface_hub import get_token
                if get_token() is None:
                    sys.exit("Belum login Hugging Face. Jalankan dulu:  hf auth login")
            except ImportError:
                pass
            self.fs = HfFileSystem()
            self.root = f"datasets/{repo_id}"

    def list_parquet(self):
        if self.local_repo:
            out = []
            for d, _, files in os.walk(self.root):
                out += [os.path.relpath(os.path.join(d, f), self.root).replace("\\", "/") for f in files if f.endswith(".parquet")]
            return sorted(out)
        from huggingface_hub import list_repo_files
        return sorted(f for f in list_repo_files(self.repo_id, repo_type="dataset") if f.endswith(".parquet"))

    def open_remote(self, f):
        return self.fs.open(f"{self.root}/{f}", "rb")

    def local_path(self, f):
        """Path lokal file parquet (diunduh dulu bila sumbernya Hugging Face)."""
        if self.local_repo:
            return os.path.join(self.root, f), False
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(self.repo_id, f, repo_type="dataset", local_dir=self.raw_dir)
        return p, True


# ----------------------------------------------------------------------------------------------
# 1. Indeks metadata
# ----------------------------------------------------------------------------------------------
def build_index(src, files, cache_path):
    if os.path.exists(cache_path):
        log("Indeks metadata sudah ada, dipakai ulang:", cache_path)
        return pd.read_parquet(cache_path)
    frames, audio_col = [], None
    for k, f in enumerate(files):
        with src.open_remote(f) as fh:
            pf = pq.ParquetFile(fh)
            schema = pf.schema_arrow
            acol = next((n for n in schema.names if str(schema.field(n).type).startswith("struct")
                         and "bytes" in str(schema.field(n).type)), None)
            if acol is None:
                log(f"  {f}: tidak ada kolom audio, dilewati"); continue
            audio_col = audio_col or acol
            other = [n for n in schema.names if n != acol]
            t = pf.read(columns=other).to_pandas()
            sizes = [pf.metadata.row_group(i).num_rows for i in range(pf.metadata.num_row_groups)]
        t["_file"] = f
        t["_audio_col"] = acol
        t["_rg"] = np.repeat(np.arange(len(sizes)), sizes)
        t["_row"] = np.concatenate([np.arange(n) for n in sizes]) if sizes else []
        frames.append(t)
        log(f"  metadata {k + 1}/{len(files)}: {f} ({len(t):,} baris)")
    if not frames:
        sys.exit("Tidak ada file parquet berisi audio.")
    df = pd.concat(frames, ignore_index=True)
    for c in df.columns:
        if df[c].dtype == object and not c.startswith("_"):
            df[c] = df[c].astype(str)
    df.to_parquet(cache_path, index=False)
    return df


def standardize(df, overrides):
    cols = guess_cols([c for c in df.columns if not c.startswith("_")], overrides)
    log("Kolom yang dipakai:", cols)
    for need in ("label", "language", "split"):
        if need not in cols:
            sys.exit(f"Kolom {need} tidak ditemukan. Kolom yang ada: {list(df.columns)}. Pakai --cols {need}=<nama>.")
    out = pd.DataFrame({
        "label": df[cols["label"]].map(to_spoof).astype(int),
        "language": df[cols["language"]].map(norm_lang),
        "split": df[cols["split"]].map(lambda v: SPLIT_MAP.get(str(v).strip().lower(), str(v).strip().lower())),
        "generator": df[cols["generator"]].astype(str) if "generator" in cols else "unknown",
        "text": df[cols["text"]].astype(str) if "text" in cols else "",
        "speaker": df[cols["speaker"]].astype(str) if "speaker" in cols else "",
        "_file": df["_file"], "_rg": df["_rg"], "_row": df["_row"], "_audio_col": df["_audio_col"],
    })
    out.loc[out["label"] == 0, "generator"] = "bonafide"
    return out


def quotas(counts, n):
    q = (counts / counts.sum() * n).round().astype(int)
    q.iloc[0] += n - q.sum()
    return q


def select_rows(idx, langs, max_per_cell, seed):
    sub = idx[idx["language"].isin(langs)].copy()
    if sub.empty:
        sys.exit(f"Tidak ada data untuk bahasa {langs}. Bahasa yang ada: {sorted(idx['language'].unique())}")
    bad = ~sub["split"].isin(["train", "validation", "test"])
    if bad.any():
        log(f"Peringatan: {bad.sum():,} baris dengan split tidak dikenal dibuang: {sub.loc[bad, 'split'].unique()[:5]}")
        sub = sub[~bad]

    # kebocoran kalimat: per bahasa, kalimat yang ada di validation/test dibuang dari train
    drop = pd.Series(False, index=sub.index)
    for lang, g in sub.groupby("language"):
        held = set(g.loc[g["split"] != "train", "text"]) - {"", "nan", "None"}
        drop |= (sub["language"] == lang) & (sub["split"] == "train") & sub["text"].isin(held)
    log(f"Baris train yang kalimatnya juga ada di validation/test (dibuang): {drop.sum():,}")
    sub = sub[~drop]

    if max_per_cell:
        rng = np.random.default_rng(seed)
        parts = []
        for (lang, split, lab), g in sub.groupby(["language", "split", "label"]):
            if len(g) <= max_per_cell:
                parts.append(g); continue
            if lab == 1 and g["generator"].nunique() > 1:
                for gen, n in quotas(g["generator"].value_counts(), max_per_cell).items():
                    gg = g[g["generator"] == gen]
                    if n > 0:
                        parts.append(gg.sample(min(n, len(gg)), random_state=int(rng.integers(1 << 31))))
            else:
                parts.append(g.sample(max_per_cell, random_state=int(rng.integers(1 << 31))))
        sub = pd.concat(parts)
    return sub.sort_values(["_file", "_rg", "_row"]).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# 2. Proses audio
# ----------------------------------------------------------------------------------------------
def process_item(item):
    """Dijalankan di proses worker. item = (bytes_audio, panjang_sampel) -> (int16 array | None, durasi_s)."""
    raw, n = item
    try:
        y, sr = common.decode_bytes(raw)
        y = common.clean_audio(y, sr)
        return common.to_int16(common.fix_length(y, n)), len(y) / common.SR
    except Exception:
        return None, 0.0


def safe_name(f):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", f.replace(".parquet", ""))


def process_file(src, f, rows, out_dir, pool, delete_raw):
    name = safe_name(f)
    done_flag = os.path.join(out_dir, "done", name + ".parquet")
    if os.path.exists(done_flag):
        old = pd.read_parquet(done_flag)
        if "_rg" in old and set(zip(old["_rg"], old["_row"])) == set(zip(rows["_rg"], rows["_row"])):
            return old
        log("  pilihan data berubah sejak proses sebelumnya, file ini diproses ulang")
    t0 = time.time()
    path, downloaded = src.local_path(f)
    log(f"  file siap ({os.path.getsize(path) / 1e9:.2f} GB, {time.time() - t0:.0f} s), memproses {len(rows):,} klip")

    rows = rows.copy()
    rows["shard"] = ""; rows["pos"] = -1; rows["ok"] = False; rows["duration_s"] = 0.0
    shards = {}
    for split, g in rows.groupby("split"):
        n_samp = int((common.TRAIN_STORE_SEC if split == "train" else common.CLIP_SEC) * common.SR)
        rel = f"shards/{split}/{name}.npy"
        tmp = os.path.join(out_dir, rel + ".tmp")
        os.makedirs(os.path.dirname(tmp), exist_ok=True)
        shards[split] = (np.lib.format.open_memmap(tmp, mode="w+", dtype=np.int16, shape=(len(g), n_samp)), n_samp, rel, tmp)
        rows.loc[g.index, "shard"] = rel
        rows.loc[g.index, "pos"] = np.arange(len(g))

    acol = rows["_audio_col"].iloc[0]
    n_done = 0
    fh = open(path, "rb")
    pf = pq.ParquetFile(fh)
    for rg, g in rows.groupby("_rg"):
        col = pf.read_row_group(int(rg), columns=[acol]).column(0)
        items = []
        for r, split in zip(g["_row"], g["split"]):
            v = col[int(r)].as_py()
            raw = v.get("bytes") if isinstance(v, dict) else v
            items.append((raw, shards[split][1]))
        for i, (x, dur) in zip(g.index, pool.map(process_item, items, chunksize=8)):
            if x is not None:
                arr = shards[rows.at[i, "split"]][0]
                arr[rows.at[i, "pos"]] = x
                rows.at[i, "ok"] = True; rows.at[i, "duration_s"] = dur
        n_done += len(g)
        el = time.time() - t0
        print(f"\r    {n_done:,}/{len(rows):,} klip ({n_done / max(el, 1e-9):.0f} klip/s)", end="", flush=True)
    print()
    del pf, col
    fh.close()
    moves = []
    for arr, _, rel, tmp in shards.values():
        arr.flush()
        moves.append((tmp, os.path.join(out_dir, rel)))
    shards.clear(); del arr          # tutup semua memmap dulu (Windows tidak bisa rename file yang masih terbuka)
    import gc; gc.collect()
    for tmp, final in moves:
        os.replace(tmp, final)
    keep = ["shard", "pos", "ok", "split", "label", "language", "generator", "text", "speaker", "duration_s",
            "_file", "_rg", "_row"]
    meta = rows[keep]
    os.makedirs(os.path.dirname(done_flag), exist_ok=True)
    meta.to_parquet(done_flag, index=False)
    if delete_raw and downloaded:
        try:
            os.remove(path)
        except OSError:
            pass
    log(f"  selesai: {meta['ok'].sum():,}/{len(meta):,} klip berhasil, {(time.time() - t0) / 60:.1f} menit")
    return meta


# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_full", help="folder output data siap latih")
    ap.add_argument("--repo", default=REPO_ID)
    ap.add_argument("--local-repo", default=None, help="folder lokal berisi file parquet (bila sudah diunduh manual)")
    ap.add_argument("--raw-dir", default=None, help="tempat unduhan parquet mentah (default <out>/raw)")
    ap.add_argument("--langs", nargs="+", default=["id", "ms", "th", "vi", "hi", "ta"],
                    help="kode bahasa. 'en' hanya berisi suara asli, jadi tidak disarankan")
    ap.add_argument("--max-per-cell", type=int, default=None,
                    help="batas klip per (bahasa, split, label). Kosong = semua data")
    ap.add_argument("--files", nargs="*", default=None, help="pola nama file parquet yang diproses (untuk uji coba)")
    ap.add_argument("--cols", nargs="*", default=[], help="override nama kolom, contoh: label=label generator=source_model")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--delete-raw", action="store_true", help="hapus parquet mentah setelah diproses (hemat disk)")
    ap.add_argument("--index-only", action="store_true", help="hanya buat indeks dan tampilkan perkiraan ukuran")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    src = Source(args.repo, args.local_repo, args.raw_dir or os.path.join(out, "raw"))
    overrides = dict(c.split("=", 1) for c in args.cols)

    files = src.list_parquet()
    if args.files:
        files = [f for f in files if any(fnmatch.fnmatch(f, p) for p in args.files)]
    log(f"{len(files)} file parquet")

    idx = standardize(build_index(src, files, os.path.join(out, "index_raw.parquet")), overrides)
    log("Distribusi seluruh dataset (bahasa x split x label):")
    print(pd.crosstab([idx["language"], idx["split"]], idx["label"].map({0: "asli", 1: "palsu"})).to_string())

    sel = select_rows(idx, args.langs, args.max_per_cell, args.seed)
    log("Data yang dipakai:")
    print(pd.crosstab([sel["language"], sel["split"]], sel["label"].map({0: "asli", 1: "palsu"}), margins=True).to_string())
    n_tr = (sel["split"] == "train").sum()
    gb = (n_tr * common.TRAIN_STORE_SEC + (len(sel) - n_tr) * common.CLIP_SEC) * common.SR * 2 / 1e9
    log(f"Perkiraan ukuran data hasil praproses: {gb:.0f} GB "
        f"(ditambah file parquet mentah yang sedang diproses, sekitar 2-3 GB bila --delete-raw)")
    sel.to_parquet(os.path.join(out, "selected.parquet"), index=False)
    if args.index_only:
        return

    metas = []
    t_all = time.time()
    todo = [f for f in files if f in set(sel["_file"])]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for k, f in enumerate(todo):
            log(f"[{k + 1}/{len(todo)}] {f}")
            metas.append(process_file(src, f, sel[sel["_file"] == f], out, pool, args.delete_raw))
            el = (time.time() - t_all) / 60
            log(f"  total berjalan {el:.0f} menit, perkiraan sisa {el / (k + 1) * (len(todo) - k - 1):.0f} menit")

    meta = pd.concat(metas, ignore_index=True)
    meta.to_parquet(os.path.join(out, "meta.parquet"), index=False)
    ok = meta[meta["ok"]]
    log(f"SELESAI. {len(ok):,}/{len(meta):,} klip berhasil diproses. Metadata: {os.path.join(out, 'meta.parquet')}")
    print(pd.crosstab([ok["language"], ok["split"]], ok["label"].map({0: "asli", 1: "palsu"}), margins=True).to_string())
    print("\nRata-rata durasi setelah trim (detik), cek bias durasi:")
    print(ok.groupby(["split", "label"])["duration_s"].mean().round(2).unstack().to_string())


if __name__ == "__main__":
    main()
