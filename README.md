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
- **Jangan masuk ke GitHub.** Tambahkan `data_full/`, `data_kecil/`, dan `runs/` ke `.gitignore`. Untuk aplikasi cukup simpan `model_package.pt` dari model terpilih: LCNN hanya sekitar 1 MB, sedangkan wav2vec 2.0 lebih dari 1 GB.
