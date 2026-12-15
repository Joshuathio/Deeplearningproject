"""Tahap 2: melatih model final dari data hasil prepare_data.py.

Contoh:
  python train.py --data data_full --model lcnn                       # model utama untuk aplikasi
  python train.py --data data_full --model lcnn --augment codec       # versi tahan kompresi WhatsApp/telepon
  python train.py --data data_full --model w2v2_top6 --lr 3e-5 --batch-size 16
  python train.py --data data_full --model lcnn --resume              # melanjutkan training yang terputus

Hasil di runs/<nama>/ :
  model_package.pt   -> dipakai predict.py dan backend web
  results.json       -> metrik test (total, per bahasa, per generator)
  curves.png         -> kurva loss, akurasi, EER validation
  test_scores.parquet-> skor setiap klip test, untuk analisis kesalahan
"""
import argparse
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score,
                             roc_curve)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import common


# ----------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------
class ShardDataset(Dataset):
    """Membaca klip int16 dari shard .npy. Shard dibuka di masing-masing worker (aman untuk Windows)."""
    def __init__(self, meta, data_dir, train=False, codecs=(), codec_prob=0.0):
        self.data_dir = data_dir
        self.shard = meta["shard"].to_numpy()
        self.pos = meta["pos"].to_numpy().astype(np.int64)
        self.y = meta["label"].to_numpy().astype(np.float32)
        self.train, self.codecs, self.codec_prob = train, list(codecs), codec_prob
        self._open = {}

    def __len__(self):
        return len(self.pos)

    def _arr(self, rel):
        a = self._open.get(rel)
        if a is None:
            a = np.load(os.path.join(self.data_dir, rel), mmap_mode="r")
            self._open[rel] = a
        return a

    def __getitem__(self, i):
        x = common.from_int16(self._arr(self.shard[i])[self.pos[i]])
        n = common.CLIP_LEN
        if len(x) > n:
            s = random.randint(0, len(x) - n) if self.train else (len(x) - n) // 2
            x = x[s:s + n]
        if self.codecs and random.random() < self.codec_prob:
            try:
                x = common.codec_roundtrip(x, random.choice(self.codecs))
                rms = float(np.sqrt(np.mean(x ** 2))) + 1e-8
                x = np.clip(x * (common.TARGET_RMS / rms), -1, 1).astype(np.float32)
            except Exception:
                pass
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(self.y[i])

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_open"] = {}
        return d


def worker_init(_):
    s = torch.initial_seed() % (2 ** 32)
    random.seed(s); np.random.seed(s)


def load_meta(data_dir, langs=None):
    p = os.path.join(data_dir, "meta.parquet")
    if not os.path.exists(p):
        sys.exit(f"{p} tidak ditemukan. Jalankan prepare_data.py dulu.")
    m = pd.read_parquet(p)
    m = m[m["ok"]].reset_index(drop=True)
    if langs:
        m = m[m["language"].isin(langs)].reset_index(drop=True)
    return m


def balanced_weights(m):
    """Dalam setiap bahasa, suara asli dan palsu mendapat porsi sama. Porsi bahasa sebanding jumlah datanya."""
    cell = m.groupby(["language", "label"])["label"].transform("size")
    lang = m.groupby("language")["label"].transform("size")
    return (lang / cell / 2).to_numpy(dtype=np.float64)


def stratified_cap(m, per_cell, seed):
    if not per_cell:
        return m
    parts = [g.sample(min(len(g), per_cell), random_state=seed) for _, g in m.groupby(["language", "label"])]
    return pd.concat(parts).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------
# Augmentasi di GPU
# ----------------------------------------------------------------------------------------------
def add_noise(x, p=0.5, snr_db=(10, 30)):
    b = x.shape[0]
    mask = (torch.rand(b, device=x.device) < p).float().unsqueeze(1)
    snr = torch.empty(b, device=x.device).uniform_(*snr_db).unsqueeze(1)
    sig = x.pow(2).mean(1, keepdim=True)
    return x + mask * torch.randn_like(x) * torch.sqrt(sig / (10 ** (snr / 10)))


def random_lowpass(x, p=0.3, cutoffs=(3400, 4000, 5500)):
    """Meniru bandwidth sempit (telepon / mikrofon murah) dengan memotong frekuensi tinggi di domain FFT."""
    b = x.shape[0]
    sel = torch.rand(b, device=x.device) < p
    if not sel.any():
        return x
    X = torch.fft.rfft(x[sel].float(), dim=-1)
    freqs = torch.fft.rfftfreq(x.shape[-1], 1 / common.SR).to(x.device)
    cut = torch.tensor(cutoffs, device=x.device, dtype=torch.float32)[torch.randint(len(cutoffs), (int(sel.sum()),), device=x.device)]
    X = X * (freqs.unsqueeze(0) <= cut.unsqueeze(1))
    x = x.clone()
    x[sel] = torch.fft.irfft(X, n=x.shape[-1], dim=-1).to(x.dtype)
    return x


# ----------------------------------------------------------------------------------------------
# Metrik
# ----------------------------------------------------------------------------------------------
def compute_eer(y, s):
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


@torch.no_grad()
def run_inference(model, loader, device, amp=True):
    model.eval()
    scores, ys, loss_sum = [], [], 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp and device == "cuda"):
            s = model(x)
        s = s.float()
        loss_sum += F.binary_cross_entropy_with_logits(s, y, reduction="sum").item()
        scores.append(s.cpu()); ys.append(y.cpu())
    s, y = torch.cat(scores).numpy(), torch.cat(ys).numpy()
    return s, y, loss_sum / max(len(y), 1)


def metrics_report(m, scores, thr):
    """m: metadata test (urutan sama dengan scores). thr: ambang logit dari data validation."""
    y = m["label"].to_numpy()
    pred = (scores >= thr).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "eer": compute_eer(y, scores)[0], "acc": float(accuracy_score(y, pred)), "precision": float(prec),
        "recall": float(rec), "f1": float(f1), "auc": float(roc_auc_score(y, scores)) if len(set(y)) > 1 else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "bonafide_fpr": float(fp / max(fp + tn, 1)),
        "n": int(len(y)),
    }
    d = m.assign(score=scores, pred=pred)
    out["per_language"] = {}
    for lang, g in d.groupby("language"):
        yy = g["label"].to_numpy()
        out["per_language"][lang] = {
            "eer": compute_eer(yy, g["score"].to_numpy())[0],
            "acc": float((g["pred"] == g["label"]).mean()),
            "bonafide_fpr": float(g.loc[g.label == 0, "pred"].mean()) if (g.label == 0).any() else float("nan"),
            "spoof_recall": float(g.loc[g.label == 1, "pred"].mean()) if (g.label == 1).any() else float("nan"),
            "n": int(len(g)),
        }
    out["recall_per_generator"] = d[d.label == 1].groupby("generator")["pred"].mean().round(4).to_dict()
    return out


def inference_ms_cpu(model, n=20):
    m = model.to("cpu").eval()
    x = torch.randn(1, common.CLIP_LEN)
    with torch.no_grad():
        for _ in range(3):
            m(x)
        t = []
        for _ in range(n):
            t0 = time.perf_counter(); m(x); t.append(time.perf_counter() - t0)
    return float(np.median(t) * 1000)


def plot_curves(hist, best_epoch, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(h.epoch, h.train_loss, "o-", label="train"); ax[0].plot(h.epoch, h.val_loss, "s-", label="validation")
    ax[0].set_title("Loss (BCE)"); ax[0].legend()
    ax[1].plot(h.epoch, h.train_acc * 100, "o-", label="train"); ax[1].plot(h.epoch, h.val_acc * 100, "s-", label="validation")
    ax[1].set_title("Akurasi (%)"); ax[1].legend()
    ax[2].plot(h.epoch, h.val_eer * 100, "s-", color="C2")
    ax[2].axvline(best_epoch, ls="--", color="gray", lw=1, label=f"terbaik (epoch {best_epoch})")
    ax[2].set_title("EER validasi (%)"); ax[2].legend()
    for a in ax:
        a.set_xlabel("Epoch"); a.grid(alpha=.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


class Tee:
    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        line = time.strftime("[%H:%M:%S] ") + s
        print(line, flush=True)
        self.f.write(line + "\n"); self.f.flush()


# ----------------------------------------------------------------------------------------------
def make_optimizer(name, params, lr, wd):
    if name == "adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data_full")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--name", default=None, help="nama run (default: <model>_<augment>)")
    ap.add_argument("--model", default="lcnn", choices=common.MODELS)
    ap.add_argument("--w2v2-name", default=None, help="nama/folder model wav2vec 2.0 (default XLS-R 300M)")
    ap.add_argument("--langs", nargs="*", default=None, help="bahasa yang dipakai (default semua yang ada di data)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5, help="early stopping: berhenti bila EER val tidak membaik n epoch")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--optimizer", default="adam", choices=["adam", "adamw"])
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--augment", default="none", choices=["none", "noise", "codec"],
                    help="codec = noise + bandwidth sempit + kompresi MP3/Opus/AMR (ffmpeg, lebih lambat)")
    ap.add_argument("--codec-prob", type=float, default=0.3)
    ap.add_argument("--samples-per-epoch", type=int, default=None, help="default: jumlah klip train")
    ap.add_argument("--val-per-cell", type=int, default=2000,
                    help="klip validation per (bahasa, label) untuk evaluasi tiap epoch. 0 = semua")
    ap.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) - 2)))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    name = args.name or f"{args.model}_{args.augment}"
    run_dir = os.path.abspath(os.path.join(args.out, name))
    os.makedirs(run_dir, exist_ok=True)
    log = Tee(os.path.join(run_dir, "train_log.txt"))
    data_dir = os.path.abspath(args.data)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    amp = not args.no_amp and device == "cuda"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
    log(f"Run: {name} | device: {dev_name} | args: {vars(args)}")

    meta = load_meta(data_dir, args.langs)
    tr_m = meta[meta.split == "train"].reset_index(drop=True)
    va_full = meta[meta.split == "validation"].reset_index(drop=True)
    te_m = meta[meta.split == "test"].reset_index(drop=True)
    va_m = stratified_cap(va_full, args.val_per_cell, args.seed)
    log("Data train:", tr_m.groupby(["language", "label"]).size().unstack().to_dict())
    log(f"train {len(tr_m):,} | val (per epoch) {len(va_m):,} dari {len(va_full):,} | test {len(te_m):,}")

    codecs = []
    if args.augment == "codec":
        codecs = common.available_codecs()
        log("Codec ffmpeg yang tersedia:", codecs or "TIDAK ADA (cek instalasi ffmpeg)")

    n_epoch = args.samples_per_epoch or len(tr_m)
    sampler = WeightedRandomSampler(torch.tensor(balanced_weights(tr_m)), num_samples=n_epoch, replacement=True,
                                    generator=torch.Generator().manual_seed(args.seed))
    kw = dict(num_workers=args.workers, pin_memory=device == "cuda", worker_init_fn=worker_init,
              persistent_workers=args.workers > 0)
    if args.workers > 0:
        kw["prefetch_factor"] = 4
    tr_dl = DataLoader(ShardDataset(tr_m, data_dir, True, codecs, args.codec_prob), batch_size=args.batch_size,
                       sampler=sampler, drop_last=True, **kw)
    va_dl = DataLoader(ShardDataset(va_m, data_dir), batch_size=args.batch_size * 2, **kw)

    model = common.build_model(args.model, w2v2_name=args.w2v2_name).to(device)
    n_total, n_train = common.count_params(model)
    log(f"Model {args.model}: {n_total:,} parameter ({n_train:,} dilatih)")
    opt = make_optimizer(args.optimizer, [p for p in model.parameters() if p.requires_grad], args.lr, args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    scaler = torch.amp.GradScaler(enabled=amp)

    ckpt_path = os.path.join(run_dir, "last.pt")
    best_path = os.path.join(run_dir, "best_state.pt")
    hist, best, best_epoch, bad, start = [], (math.inf, math.inf), 0, 0, 1
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        hist, best, best_epoch, bad, start = ck["hist"], tuple(ck["best"]), ck["best_epoch"], ck["bad"], ck["epoch"] + 1
        log(f"Melanjutkan dari epoch {start}")

    t_start = time.time()
    for ep in range(start, args.epochs + 1):
        if bad >= args.patience:
            break
        model.train(); t0 = time.time()
        loss_sum, correct, n, step = 0.0, 0, 0, 0
        n_steps = len(tr_dl)
        for x, y in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if args.augment in ("noise", "codec"):
                x = add_noise(x)
            if args.augment == "codec":
                x = random_lowpass(x)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                s = model(x)
            loss = F.binary_cross_entropy_with_logits(s.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update()
            loss_sum += loss.item() * len(y); correct += ((s.detach() > 0).float() == y).sum().item(); n += len(y)
            step += 1
            if step % 200 == 0 or step == n_steps:
                el = time.time() - t0
                print(f"\r  epoch {ep} langkah {step}/{n_steps} | loss {loss_sum / n:.4f} | "
                      f"{n / el:.0f} klip/s | sisa {el / step * (n_steps - step) / 60:.1f} menit   ", end="", flush=True)
        print()
        vs, vy, vloss = run_inference(model, va_dl, device, amp)
        veer, _ = compute_eer(vy, vs)
        rec = dict(epoch=ep, train_loss=loss_sum / n, train_acc=correct / n, val_loss=vloss,
                   val_acc=float(((vs > 0) == vy).mean()), val_eer=veer, lr=opt.param_groups[0]["lr"],
                   epoch_time_s=time.time() - t0)
        hist.append(rec)
        log(f"epoch {ep:2d} | train loss {rec['train_loss']:.4f} acc {rec['train_acc']:.4f} | val loss {vloss:.4f} "
            f"acc {rec['val_acc']:.4f} EER {veer * 100:.2f}% | lr {rec['lr']:.1e} | {rec['epoch_time_s'] / 60:.1f} menit")
        if not math.isfinite(rec["train_loss"]):
            log("Loss tidak terhingga, training dihentikan. Coba learning rate lebih kecil."); break
        sched.step(veer)
        if (veer, vloss) < best:
            best, best_epoch, bad = (veer, vloss), ep, 0
            torch.save(model.state_dict(), best_path)
            log(f"  model terbaik baru disimpan (epoch {ep})")
        else:
            bad += 1
            if bad >= args.patience:
                log(f"Early stopping: EER val tidak membaik {args.patience} epoch")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "hist": hist, "best": list(best), "best_epoch": best_epoch,
                    "bad": bad, "epoch": ep}, ckpt_path)
    train_time = time.time() - t_start

    # ---------------- evaluasi akhir ----------------
    if not os.path.exists(best_path):
        sys.exit("Tidak ada model terbaik yang tersimpan.")
    model.load_state_dict(torch.load(best_path, map_location=device))
    log("Evaluasi akhir: ambang dari seluruh data validation, metrik pada seluruh data test")
    full_kw = dict(batch_size=args.batch_size * 2, **kw)
    vs, vy, _ = run_inference(model, DataLoader(ShardDataset(va_full, data_dir), **full_kw), device, amp)
    val_eer, thr = compute_eer(vy, vs)
    ts, ty, tloss = run_inference(model, DataLoader(ShardDataset(te_m, data_dir), **full_kw), device, amp)
    test = metrics_report(te_m, ts, thr)
    test["loss"] = tloss

    te_m.assign(score=ts, pred=(ts >= thr).astype(int)).drop(columns=["shard", "pos", "ok"]).to_parquet(
        os.path.join(run_dir, "test_scores.parquet"), index=False)
    res = dict(name=name, args=vars(args), device=dev_name, params_total=n_total, params_trainable=n_train,
               train_time_s=train_time, epochs_run=len(hist), best_epoch=best_epoch, history=hist,
               val_eer=val_eer, threshold_logit=thr, test=test,
               data={"train": len(tr_m), "validation": len(va_full), "test": len(te_m),
                     "languages": sorted(meta.language.unique())})
    common.save_package(os.path.join(run_dir, "model_package.pt"), model, args.model, thr,
                        extra={"val_eer": val_eer, "test_eer": test["eer"], "test_acc": test["acc"],
                               "languages": res["data"]["languages"], "best_epoch": best_epoch, "run": name},
                        w2v2_name=args.w2v2_name)
    res["inference_ms_cpu"] = inference_ms_cpu(model)
    common.dump_json(res, os.path.join(run_dir, "results.json"))
    plot_curves(hist, best_epoch, name, os.path.join(run_dir, "curves.png"))

    log(f"TEST: EER {test['eer'] * 100:.2f}% | akurasi {test['acc'] * 100:.2f}% | F1 {test['f1']:.3f} | "
        f"AUC {test['auc']:.4f} | asli dituduh palsu {test['fp']}/{test['fp'] + test['tn']} | "
        f"palsu lolos {test['fn']}/{test['fn'] + test['tp']}")
    log("Per bahasa:")
    for lang, r in test["per_language"].items():
        log(f"  {lang}: EER {r['eer'] * 100:.2f}% | akurasi {r['acc'] * 100:.2f}% | n {r['n']:,}")
    log("Recall per generator:", {k: round(v * 100, 1) for k, v in test["recall_per_generator"].items()})
    log(f"Waktu training {train_time / 60:.1f} menit | inferensi CPU {res['inference_ms_cpu']:.1f} ms per klip")
    log(f"Model untuk aplikasi: {os.path.join(run_dir, 'model_package.pt')}")


if __name__ == "__main__":
    main()
