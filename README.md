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

## GitHub Pages

GitHub Pages menyajikan pratinjau peta statis dengan data demo sintetis saja. Upload dataset, pemrosesan Flask, login admin, evaluasi, dan verifikasi tidak berjalan di Pages. Workflow **Deploy static demo to GitHub Pages** mempublikasikan folder `docs/` saat ada push ke `main`; aktifkan **Settings → Pages → Source: GitHub Actions** untuk deploy pertama.

## Deployment ke Hugging Face Spaces

Buat Space baru dengan SDK **Docker** dan hardware **CPU Basic (free)**. Di pengaturan repositori GitHub, tambahkan:

- Repository variable `HF_SPACE` dengan nilai `username/nama-space`.
- Repository secret `HF_TOKEN` berupa token Hugging Face dengan izin tulis ke Space.

Setelah membuat variable dan secret, jalankan **Deploy to Hugging Face Spaces** dari tab **Actions → Run workflow** untuk deploy pertama. Push berikutnya ke `main` akan dideploy otomatis. Token deployment disimpan sebagai secret GitHub; jangan masukkan ke kode atau chat.

## Secrets aplikasi

Atur secrets berikut di **Settings → Variables and secrets** pada Space:

- `ADMIN_USERNAME`: username administrator.
- `ADMIN_PASSWORD`: password administrator yang kuat.
- `SECRET_KEY`: nilai acak panjang untuk mengamankan sesi Flask.

Data yang diunggah dan hasil pemrosesan disimpan sementara pada filesystem Space dan dapat hilang saat Space dimulai ulang.
