# File yang Harus Diunggah ke GitHub — Backlog `#28` (Salsabila Putri Maharani (Kolab: Vira))

**Repositori Target:** https://github.com/Viramhrani/capstone-dl-tim-7  
**Cabang Kerja Anggota:** `123450070/sprint-2 (lalu main)`  
**Status Upload Saat Ini:** Siap & terverifikasi lokal pada cabang integrasi `122450129/sprint-2` (**belum di-push ke cabang `123450070/sprint-2 (lalu main)` / `main`** agar setiap anggota mengunggah lewat akun GitHub miliknya sendiri).

| No. | Nama File | Format | Fungsi | Lokasi Repository | Wajib Upload? |
|---:|---|---|---|---|---|
| 1 | `README.md` | `.md` | Halaman depan Portofolio (Ikhtisar, 3-seed, B-min, 5 contoh, Cara menjalankan ulang) | `README.md` | Wajib |
| 2 | `requirements.txt` | `.txt` | Dependensi Python terkunci (==) termasuk pytest, onnx, onnxruntime | `requirements.txt` | Wajib |
| 3 | `.gitignore` | `config` | Mencegah data mentah/wajah/checkpoint besar masuk Git | `.gitignore` | Wajib |
| 4 | `grafik_sprint2_ringkasan.png` | `.png` | Visualisasi ringkasan & sampul Portofolio (100% bebas wajah) | `reports/grafik_sprint2_ringkasan.png` | Wajib |

## Berkas yang DILARANG Diunggah
- Foto/citra mentah (`data/tim07_web-*/kamera/*.jpg`), arsip sensor besar, `data/pose_sesi_16nov.npz`, `data/fitur_piksel_non_uji_16nov.npz`, `data/pose_landmarker_lite.task`, `*.pt/*.pth`, `.venv/`, `__pycache__/`, maupun token/sandi.
- Jangan mengubah `src/common/` dan jangan menghapus `sprint/sprint-1/`.

## Perintah Git untuk Commit & Push
```bash
git checkout 123450070/sprint-2
git add README.md requirements.txt .gitignore reports/grafik_sprint2_ringkasan.png
git commit -m "docs(#28): rapikan README Portofolio, requirements terkunci, & sampul bebas wajah"
git push -u origin 123450070/sprint-2
```

Setelah push berhasil, buka Pull Request ke `main` di https://github.com/Viramhrani/capstone-dl-tim-7/pulls lalu salin tautan PR asli ke komentar kartu `#28` di Workbench.
