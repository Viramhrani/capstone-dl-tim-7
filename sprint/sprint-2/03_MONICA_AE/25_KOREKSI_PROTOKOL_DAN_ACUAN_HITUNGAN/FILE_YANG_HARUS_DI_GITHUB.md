# File yang Harus Diunggah ke GitHub — Backlog `#25` (Monica Patricia Tanjung)

**Repositori Target:** https://github.com/Viramhrani/capstone-dl-tim-7  
**Cabang Kerja Anggota:** `123450073/sprint-2`  
**Status Upload Saat Ini:** Siap & terverifikasi lokal pada cabang integrasi `122450129/sprint-2` (**belum di-push ke cabang `123450073/sprint-2` / `main`** agar setiap anggota mengunggah lewat akun GitHub miliknya sendiri).

| No. | Nama File | Format | Fungsi | Lokasi Repository | Wajib Upload? |
|---:|---|---|---|---|---|
| 1 | `data.py` | `.py` | Pemuat protokol L2 dengan sakelar A0/A1 & LOPO-CV non-uji | `src/protokol/data.py` | Wajib |
| 2 | `mutu.py` | `.py` | Uji mutu & uji geser fisik independen -> reports/mutu-data.md | `src/protokol/mutu.py` | Wajib |
| 3 | `PROTOKOL.md` | `.md` | Dokumen protokol resmi Sprint 2 & perubahan dari Sprint 1 | `src/protokol/PROTOKOL.md` | Wajib |
| 4 | `jalankan_ablasi_sprint2.py` | `.py` | Skrip reproduksi seluruh ablation & LOPO-CV Sprint 2 | `src/protokol/jalankan_ablasi_sprint2.py` | Wajib |
| 5 | `test_protokol_sprint2.py` | `.py` | Unit test pytest untuk A0/A1, LOPO bebas holdout, mutu, repetisi & ONNX | `tests/test_protokol_sprint2.py` | Wajib |
| 6 | `acuan_hitungan.csv` | `.csv` | Acuan hitungan 14 kondisi validasi P05-P06 (tanpa wajah & tanpa angka 10) | `data/acuan_hitungan.csv` | Wajib |
| 7 | `mutu-data.md` | `.md` | Laporan hasil uji mutu & uji geser Sprint 2 | `reports/mutu-data.md` | Wajib |

## Berkas yang DILARANG Diunggah
- Foto/citra mentah (`data/tim07_web-*/kamera/*.jpg`), arsip sensor besar, `data/pose_sesi_16nov.npz`, `data/fitur_piksel_non_uji_16nov.npz`, `data/pose_landmarker_lite.task`, `*.pt/*.pth`, `.venv/`, `__pycache__/`, maupun token/sandi.
- Jangan mengubah `src/common/` dan jangan menghapus `sprint/sprint-1/`.

## Perintah Git untuk Commit & Push
```bash
git fetch origin
git checkout -B 123450073/sprint-2 origin/main
git add src/protokol/data.py src/protokol/mutu.py src/protokol/PROTOKOL.md src/protokol/jalankan_ablasi_sprint2.py tests/test_protokol_sprint2.py data/acuan_hitungan.csv reports/mutu-data.md reports/pemeriksaan_data.md .gitignore
git commit -m "feat(123450073): protokol L2 Sprint 2, sakelar A0/A1, uji mutu geser, pytest, & acuan hitungan (#25)"
git push -u origin 123450073/sprint-2
```

Setelah push berhasil, buka Pull Request ke `main` di https://github.com/Viramhrani/capstone-dl-tim-7/pulls lalu salin tautan PR asli ke komentar kartu `#25` di Workbench.
