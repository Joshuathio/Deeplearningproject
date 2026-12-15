# Training Model Final: Deteksi Suara Deepfake Multibahasa

Pipeline ini melatih model final untuk aplikasi web memakai **seluruh data SEA-Spoof**:
enam bahasa (Indonesia, Melayu, Thai, Vietnam, Hindi, Tamil), split resmi, dan pembuangan kalimat yang bocor.

Script dipisah per tahap dan dijalankan dari terminal, bukan notebook. Alasannya:
- Training bisa berjalan berjam-jam.
- DataLoader bisa memakai banyak worker di Windows.
- `common.py` nanti dipakai langsung oleh backend web, jadi preprocessing di training dan di aplikasi dijamin sama.

| File | Fungsi |
| --- | --- |
| `common.py` | Preprocessing audio, arsitektur model, simpan/muat paket model, fungsi prediksi (dipakai juga oleh web) |
| `prepare_data.py` | Mengunduh dan memproses seluruh dataset menjadi shard `.npy` |
| `train.py` | Training, early stopping, evaluasi test (total, per bahasa, per generator), membuat `model_package.pt` |
| `evaluate.py` | Uji model pada audio terkompresi (Opus/WhatsApp, MP3, AMR/telepon) |
| `predict.py` | Prediksi file audio apa saja dari terminal |

## 0. Persiapan

Taruh folder ini di `C:\Deeplearn\deepfake_product`, lalu buka terminal di VS Code:

```bash
cd C:\Deeplearn
.venv\Scripts\activate
cd deepfake_product
python -m pip install -r requirements.txt
```

Login Hugging Face (`hf auth login`) dan ffmpeg sudah terpasang dari tahap eksperimen awal, jadi tidak perlu diulang.

## 1. Cek data dan perkiraan ukuran

```bash
python prepare_data.py --out data_full --index-only
```

Perintah ini hanya membaca metadata, tanpa mengunduh audio. Ada tiga hal yang perlu dicek di outputnya:
- `Kolom yang dipakai` harus berisi `label`, `language`, `split`, dan `generator` (`source_model`)
- jumlah klip per bahasa
- perkiraan ukuran disk

Perkiraan untuk enam bahasa: sekitar 60-75 GB data hasil praproses, ditambah 2-3 GB ruang sementara.

## 2. Unduh dan praproses seluruh data

```bash
python prepare_data.py --out data_full --delete-raw
```

- File parquet diunduh satu per satu, diproses, lalu langsung dihapus (`--delete-raw`), sehingga disk tidak penuh.
- File yang hanya berisi bahasa Inggris tidak diunduh sama sekali.
- Kalau terputus (listrik mati, internet putus), cukup jalankan perintah yang sama lagi. File yang sudah selesai akan dilewati.
- Lama prosesnya terutama ditentukan kecepatan internet untuk mengunduh sekitar 60-80 GB.

Versi lebih kecil untuk uji coba cepat:

```bash
python prepare_data.py --out data_kecil --max-per-cell 5000 --delete-raw
```

## 3. Training model utama

```bash
python train.py --data data_full --model lcnn
```

Pengaturan default sama dengan Baseline di laporan progres: LCNN, Adam, learning rate 1e-4, early stopping 5 epoch.
Ada beberapa tambahan untuk data besar:

- **Sampler seimbang.** Dalam setiap bahasa, suara asli dan palsu diambil sama banyak. Tanpa ini model akan condong menebak palsu, karena jumlah suara palsu sekitar 2,4 kali suara asli.
- **Learning rate turun otomatis.** Kalau EER validation tidak membaik selama 2 epoch, learning rate diturunkan setengahnya (ReduceLROnPlateau).
- **Evaluasi cepat tiap epoch.** Validation tiap epoch memakai maksimal 2.000 klip per (bahasa, label). Seluruh data validation dan test dipakai di evaluasi akhir.
- **Bisa dilanjutkan.** Checkpoint disimpan tiap epoch. Kalau terputus, jalankan ulang dengan `--resume`.

Hasilnya ada di `runs/lcnn_none/`:
- `model_package.pt`: model + ambang keputusan, siap dipakai aplikasi
- `results.json`: EER, akurasi, F1, AUC, per bahasa, per generator
- `curves.png` dan `train_log.txt`
- `test_scores.parquet`: skor tiap klip test, untuk analisis kesalahan (misalnya F5-TTS)

## 4. Versi tahan kompresi (disarankan untuk aplikasi)

Pengguna aplikasi kemungkinan besar mengunggah voice note WhatsApp, bukan audio bersih. Jalankan juga:

```bash
python train.py --data data_full --model lcnn --augment codec
```

Augmentasi `codec` terdiri dari:
- noise acak
- pemotongan frekuensi tinggi (meniru telepon atau mikrofon murah)
- kompresi MP3/Opus/AMR sungguhan lewat ffmpeg pada 30% klip

Training ini lebih lambat karena ffmpeg berjalan di CPU.

## 5. Bandingkan pada audio terkompresi

```bash
python evaluate.py --package runs/lcnn_none/model_package.pt --data data_full
python evaluate.py --package runs/lcnn_codec/model_package.pt --data data_full
```

Pilih model untuk aplikasi berdasarkan EER pada kondisi `opus` dan `mp3`, bukan hanya kondisi `bersih`.
Ini sekaligus menjawab Langkah Selanjutnya nomor 3 di laporan progres.

## 6. Coba prediksi

```bash
python predict.py --package runs/lcnn_codec/model_package.pt rekaman_saya.wav voice_note.opus
```

- Audio panjang dipecah menjadi jendela 4 detik dengan overlap 50%, lalu skornya dirata-rata.
- Probabilitas sudah digeser supaya 50% sama dengan ambang EER dari data validation.

## Opsi lain

| Kebutuhan | Perintah |
| --- | --- |
| Model wav2vec 2.0, 6 layer teratas ikut dilatih | `python train.py --data data_full --model w2v2_top6 --lr 3e-5 --batch-size 16` |
| Hanya bahasa tertentu | `python train.py --data data_full --langs id ms` |
| Epoch lebih pendek | `--samples-per-epoch 100000` |
| Kurangi worker bila RAM penuh | `--workers 4` |

## Catatan

- **Hanya untuk penelitian/kelas.** SEA-Spoof hanya boleh dipakai untuk penelitian non-komersial, jadi aplikasi ini hanya untuk demo kelas, bukan produk komersial.
- **Bahasa Inggris tidak dipakai.** Di SEA-Spoof bahasa Inggris hanya berisi suara asli, sehingga model bisa belajar jalan pintas "bahasa Inggris = asli". Akibatnya, skor untuk audio berbahasa Inggris di aplikasi belum bisa dipercaya.
- **Jangan masuk ke GitHub.** Tambahkan `data_full/`, `data_kecil/`, dan `runs/` ke `.gitignore`. Untuk aplikasi cukup simpan `model_package.pt` dari model terpilih di folder `models/`. LCNN sekitar 1 MB, CNN-BiLSTM sekitar 3 MB, sedangkan wav2vec 2.0 lebih dari 1 GB.

## 7. Aplikasi web

Aplikasi web memakai `common.py` yang sama dengan training, jadi preprocessing-nya identik.
Model default ada di `models/model_package.pt`. Saat ini isinya CNN-BiLSTM + codec, model terbaik dari 6 run.

```bash
python -m pip install -r requirements-web.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Lalu buka http://127.0.0.1:8000 di browser.

- **Mengganti model.** Salin `model_package.pt` dari folder `runs/<nama_run>/` ke `models/`, atau jalankan dengan variabel lingkungan:
  `$env:MODEL_PATH="runs\lcnn_codec\model_package.pt"; python -m uvicorn app:app`.
  Angka akurasi yang tampil di halaman diambil dari `models/model_card.json`, jadi perbarui file itu juga kalau modelnya diganti.
- **Merekam dari mikrofon.** Fitur ini hanya bisa dipakai di `localhost` atau lewat `https`.
- **Audio pengguna tidak disimpan.** File hanya diproses di memori, termasuk saat ffmpeg dipakai untuk format seperti Opus/M4A.
- **Perintah API:**
  - `POST /api/analyze`: kirim form-data `file`. Hasilnya `verdict` (`asli` / `ragu` / `palsu`), `prob_fake`, dan skor per bagian (`windows`).
  - `GET /api/info`: informasi model.
- **Ambang tampilan.** Skor di bawah 0,3 dianggap suara orang, di atas 0,7 dianggap buatan AI, dan di antaranya "belum pasti". Skornya sudah dikalibrasi, sehingga 0,5 sama dengan ambang EER dari data validation.

### Frontend (TypeScript)

Kode tampilan ditulis dengan TypeScript + Vite dan berada di folder `frontend/`:

| File | Isi |
| --- | --- |
| `src/main.ts` | Alur halaman: upload, rekam, tampilkan hasil |
| `src/api.ts` | Tipe data hasil (`AnalysisResult`) dan pemanggilan `/api/analyze` |
| `src/waveform.ts` | Menggambar gelombang audio dan warna tiap bagian |
| `src/recorder.ts` | Rekam dari mikrofon |
| `src/style.css`, `index.html` | Tampilan |

Folder `web/` adalah hasil build yang dilayani `app.py`. Folder ini sudah disertakan, jadi aplikasi bisa langsung jalan tanpa Node.js.
Node.js (versi 20.19 atau lebih baru) hanya dibutuhkan kalau kalian mengubah tampilan:

```bash
cd frontend
npm install
npm run build        # cek tipe TypeScript lalu build ulang ke ../web
```

Untuk mengedit sambil melihat perubahan langsung, jalankan backend (`python -m uvicorn app:app --port 8000`) di satu terminal,
lalu `npm run dev` di terminal lain dan buka alamat yang muncul (http://localhost:5173/static/).
Tambahkan `frontend/node_modules/` ke `.gitignore`.

## 8. Deploy ke Hugging Face Spaces

File deploy ada di folder `deploy/`: Dockerfile (PyTorch versi CPU, ffmpeg) dan README berisi konfigurasi Space.

1. Buat Space baru di https://huggingface.co/new-space dengan pilihan **SDK: Docker**, template **Blank**, dan hardware **CPU basic** (gratis).
2. Token Hugging Face yang lama hanya bisa membaca (Read). Buat token baru dengan izin **Write** di Settings → Access Tokens, lalu jalankan `hf auth login` dan tempel token itu.
3. Siapkan dan upload:
   ```bash
   python make_space.py
   hf upload <username>/<nama-space> hf_space . --repo-type space
   ```
4. Buka halaman Space, lalu lihat tab **Logs**. Build pertama butuh sekitar 5-10 menit. Setelah muncul `Uvicorn running`, aplikasinya bisa dibuka lewat link Space.

Setiap kali model atau tampilan diubah, ulangi langkah 3. Tambahkan `hf_space/` ke `.gitignore`, karena folder ini dibuat otomatis.
Space gratis akan tidur kalau lama tidak dibuka, jadi akses pertama setelahnya bisa butuh sekitar 1 menit.
