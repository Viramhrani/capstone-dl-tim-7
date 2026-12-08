# File yang Harus Diunggah ke GitHub — Backlog `#23` (Monica Patricia Tanjung)

**Repositori Target:** https://github.com/Viramhrani/capstone-dl-tim-7  
**Cabang Kerja Anggota:** `123450073/sprint-2`  
**Status Upload Saat Ini:** Siap & terverifikasi lokal pada cabang integrasi `122450129/sprint-2` (**belum di-push ke cabang `123450073/sprint-2` / `main`** agar setiap anggota mengunggah lewat akun GitHub miliknya sendiri).

| No. | Nama File | Format | Fungsi | Lokasi Repository | Wajib Upload? |
|---:|---|---|---|---|---|
| 1 | `run.py` | `.py` | Model TemporalAE Sprint 2 (GroupNorm + clamp + sakelar ablation) | `models/123450073/run.py` | Wajib |
| 2 | `catatan.md` | `.md` | Dokumentasi penyempurnaan AE, 4 kelompok ablation, 3 seed & LOPO | `models/123450073/catatan.md` | Wajib |
| 3 | `metrics.json` | `.json` | Hasil baku evaluasi validasi (`n_test=0`) | `results/123450073/metrics.json` | Wajib |
| 4 | `pred_val.npy` | `.npy` | Prediksi 112 klip validasi | `results/123450073/pred_val.npy` | Wajib |
| 5 | `training_log.json` | `.json` | Log parameter (11.932), val_recon_mse, & latensi CPU | `results/123450073/training_log.json` | Wajib |
| 6 | `seeds_summary.json` | `.json` | Rekap 3 seed mean ± std | `results/123450073/seeds_summary.json` | Wajib |
| 7 | `123450073.md` | `.md` | Laporan perorangan Sprint 2 (≤ 1.200 kata) | `reports/individu/123450073.md` | Wajib |

## Berkas yang DILARANG Diunggah
- Foto/citra mentah (`data/tim07_web-*/kamera/*.jpg`), arsip sensor besar, `data/pose_sesi_16nov.npz`, `data/fitur_piksel_non_uji_16nov.npz`, `data/pose_landmarker_lite.task`, `*.pt/*.pth`, `.venv/`, `__pycache__/`, maupun token/sandi.
- Jangan mengubah `src/common/` dan jangan menghapus `sprint/sprint-1/`.

## Perintah Git untuk Commit & Push
```bash
git checkout 123450073/sprint-2
git add models/123450073/run.py models/123450073/catatan.md results/123450073/ reports/individu/123450073.md
git commit -m "feat(123450073): penyempurnaan AE GroupNorm, ablation >=2, dan 3 seed (#23)"
git push -u origin 123450073/sprint-2
```

Setelah push berhasil, buka Pull Request ke `main` di https://github.com/Viramhrani/capstone-dl-tim-7/pulls lalu salin tautan PR asli ke komentar kartu `#23` di Workbench.
