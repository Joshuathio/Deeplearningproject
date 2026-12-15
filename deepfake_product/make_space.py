"""Menyiapkan folder hf_space/ berisi semua file yang dibutuhkan Hugging Face Spaces.

Jalankan ulang setiap kali model (models/) atau tampilan (web/) diubah, lalu upload lagi:
  python make_space.py
  hf upload <username>/<nama-space> hf_space . --repo-type space
"""
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "hf_space")

FILES = ["app.py", "common.py"]
DIRS = ["models", "web"]
DEPLOY = ["Dockerfile", "requirements.txt", "README.md", ".dockerignore"]


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)
    for f in FILES:
        shutil.copy2(os.path.join(HERE, f), OUT)
    for d in DIRS:
        shutil.copytree(os.path.join(HERE, d), os.path.join(OUT, d))
    for f in DEPLOY:
        shutil.copy2(os.path.join(HERE, "deploy", f), OUT)
    if not os.path.exists(os.path.join(OUT, "models", "model_package.pt")):
        raise SystemExit("models/model_package.pt tidak ditemukan.")
    if not os.path.exists(os.path.join(OUT, "web", "index.html")):
        raise SystemExit("web/index.html tidak ditemukan. Jalankan 'npm run build' di folder frontend.")
    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(OUT) for f in fs)
    print(f"Siap: {OUT} ({total / 1e6:.1f} MB)")
    for d, _, fs in os.walk(OUT):
        for f in sorted(fs):
            print("  ", os.path.relpath(os.path.join(d, f), OUT))


if __name__ == "__main__":
    main()
