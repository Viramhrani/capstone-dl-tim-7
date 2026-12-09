# File yang Harus Diunggah ke GitHub — Backlog `#24` (Salsabila Putri Maharani)

**Repositori Target:** https://github.com/Viramhrani/capstone-dl-tim-7  
**Cabang Kerja Anggota:** `123450070/sprint-2`  
**Status Upload Saat Ini:** Siap & terverifikasi lokal pada cabang integrasi `122450129/sprint-2` (**belum di-push ke cabang `123450070/sprint-2` / `main`** agar setiap anggota mengunggah lewat akun GitHub miliknya sendiri).

| No. | Nama File | Format | Fungsi | Lokasi Repository | Wajib Upload? |
|---:|---|---|---|---|---|
| 1 | `fitur_sendi_rf.py` | `.py` | Pembanding non-DL RF/SVM dengan sakelar subset fitur & class_weight | `src/pembanding/fitur_sendi_rf.py` | Wajib |
| 2 | `catatan_non_dl.md` | `.md` | Catatan Analis berisi seluruh ablation non-DL & R0/R1 | `src/pembanding/catatan_non_dl.md` | Wajib |
| 3 | `hitung_repetisi.py` | `.py` | Pipeline deteksi puncak sudut pose (R0 vs R1) | `src/tim/hitung_repetisi.py` | Wajib |
| 4 | `metrics.json & seeds_summary.json` | `.json` | Hasil valid 3 seed non-DL RF & baseline | `results/pembanding_rf/ & results/baseline/` | Wajib |
| 5 | `hasil_hitung_repetisi.md` | `.md` | Tabel evaluasi R0 vs R1 pada 14 kondisi validasi | `reports/hasil_hitung_repetisi.md` | Wajib |

## Berkas yang DILARANG Diunggah
- Foto/citra mentah (`data/tim07_web-*/kamera/*.jpg`), arsip sensor besar, `data/pose_sesi_16nov.npz`, `data/fitur_piksel_non_uji_16nov.npz`, `data/pose_landmarker_lite.task`, `*.pt/*.pth`, `.venv/`, `__pycache__/`, maupun token/sandi.
- Jangan mengubah `src/common/` dan jangan menghapus `sprint/sprint-1/`.

## Perintah Git untuk Commit & Push
```bash
git checkout 123450070/sprint-2
git add src/pembanding/ src/tim/ results/pembanding_rf/ results/baseline/ results/hitung_repetisi/ reports/hasil_hitung_repetisi.md
git commit -m "feat(123450070): pembanding non-DL 3 seed, ablation RF/SVM, & hitung repetisi R0/R1 (#24)"
git push -u origin 123450070/sprint-2
```

Setelah push berhasil, buka Pull Request ke `main` di https://github.com/Viramhrani/capstone-dl-tim-7/pulls lalu salin tautan PR asli ke komentar kartu `#24` di Workbench.
