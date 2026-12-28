---
title: WebGIS PLN
emoji: ⚡
colorFrom: yellow
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# WebGIS PLN

WebGIS untuk deteksi dan perbaikan data lokasi pelanggan listrik.

## Konfigurasi Space

Atur dua secrets berikut di **Settings → Variables and secrets** sebelum menjalankan aplikasi:

- `ADMIN_USERNAME`: username administrator.
- `ADMIN_PASSWORD`: password administrator yang kuat.
- `SECRET_KEY`: nilai acak panjang untuk mengamankan sesi Flask.

Data yang diunggah dan hasil pemrosesan disimpan sementara pada filesystem Space dan dapat hilang saat Space dimulai ulang.
