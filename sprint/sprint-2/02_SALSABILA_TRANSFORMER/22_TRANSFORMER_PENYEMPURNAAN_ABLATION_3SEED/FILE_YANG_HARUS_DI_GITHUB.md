# File yang Harus Diunggah ke GitHub — Backlog `#22` (Salsabila Putri Maharani)

**Repositori Target:** https://github.com/Viramhrani/capstone-dl-tim-7  
**Cabang Kerja Anggota:** `123450070/sprint-2`  
**Status Upload Saat Ini:** Siap & terverifikasi lokal pada cabang integrasi `122450129/sprint-2` (**belum di-push ke cabang `123450070/sprint-2` / `main`** agar setiap anggota mengunggah lewat akun GitHub miliknya sendiri).

| No. | Nama File | Format | Fungsi | Lokasi Repository | Wajib Upload? |
|---:|---|---|---|---|---|
| 1 | `run.py` | `.py` | Model Patchify Transformer Sprint 2 (tetap ramping + sakelar ablation) | `models/123450070/run.py` | Wajib |
| 2 | `catatan.md` | `.md` | Dokumentasi 5 kelompok ablation, 3 seed & LOPO-CV | `models/123450070/catatan.md` | Wajib |
| 3 | `metrics.json` | `.json` | Hasil evaluasi baku validasi (`n_test=0`) | `results/123450070/metrics.json` | Wajib |
| 4 | `pred_val.npy` | `.npy` | Prediksi 112 klip validasi | `results/123450070/pred_val.npy` | Wajib |
| 5 | `training_log.json` | `.json` | Log parameter & latensi CPU | `results/123450070/training_log.json` | Wajib |
| 6 | `seeds_summary.json` | `.json` | Ringkasan 3 seed mean ± std | `results/123450070/seeds_summary.json` | Wajib |
| 7 | `123450070.md` | `.md` | Laporan perorangan Sprint 2 (≤ 1.200 kata) | `reports/individu/123450070.md` | Wajib |

## Berkas yang DILARANG Diunggah
- Foto/citra mentah (`data/tim07_web-*/kamera/*.jpg`), arsip sensor besar, `data/pose_sesi_16nov.npz`, `data/fitur_piksel_non_uji_16nov.npz`, `data/pose_landmarker_lite.task`, `*.pt/*.pth`, `.venv/`, `__pycache__/`, maupun token/sandi.
- Jangan mengubah `src/common/` dan jangan menghapus `sprint/sprint-1/`.

## Perintah Git untuk Commit & Push
```bash
git fetch origin
git checkout -B 123450070/sprint-2 origin/main
git add models/123450070/run.py models/123450070/catatan.md results/123450070/ reports/individu/123450070.md
git commit -m "feat(123450070): penyempurnaan Patchify Transformer, ablation >=2, dan 3 seed (#22)"
git push -u origin 123450070/sprint-2
```

Setelah push berhasil, buka Pull Request ke `main` di https://github.com/Viramhrani/capstone-dl-tim-7/pulls lalu salin tautan PR asli ke komentar kartu `#22` di Workbench.
