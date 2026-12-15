# Image untuk Hugging Face Spaces (SDK: Docker, CPU basic gratis)
FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

# Spaces menjalankan container sebagai user dengan UID 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements.txt .
# PyTorch versi CPU (jauh lebih kecil dari versi CUDA)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user
ENV PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
