---
title: Cek Suara Buatan AI
sdk: docker
app_port: 7860
pinned: false
short_description: Periksa apakah rekaman suara atau voice note dibuat oleh AI
---

# Cek suara buatan AI

Aplikasi web untuk memeriksa apakah sebuah rekaman suara dibuat oleh AI (TTS atau voice cloning).
Model CNN-BiLSTM dilatih dengan dataset SEA-Spoof (bahasa Indonesia, Melayu, Thai, Vietnam, Hindi, Tamil),
dengan augmentasi kompresi supaya tetap akurat untuk voice note WhatsApp, MP3, dan kualitas telepon.

Proyek mata kuliah Deep Learning. Dataset SEA-Spoof hanya untuk penelitian non-komersial,
sehingga aplikasi dan model ini juga tidak untuk penggunaan komersial.
