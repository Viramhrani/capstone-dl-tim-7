# File yang Harus Diunggah ke GitHub — Backlog `#20` (Vira Putri Maharani)

**Repositori Target:** https://github.com/Viramhrani/capstone-dl-tim-7  
**Cabang Kerja Anggota:** `122450129/sprint-2`  
**Status Upload Saat Ini:** Siap & terverifikasi lokal pada cabang integrasi `122450129/sprint-2` (**belum di-push ke cabang `122450129/sprint-2` / `main`** agar setiap anggota mengunggah lewat akun GitHub miliknya sendiri).

| No. | Nama File | Format | Fungsi | Lokasi Repository | Wajib Upload? |
|---:|---|---|---|---|---|
| 1 | `run.py` | `.py` | Model 1D-CNN Sprint 2 (GroupNorm + clamp + sakelar ablation) | `models/122450129/run.py` | Wajib |
| 2 | `catatan.md` | `.md` | Dokumentasi perbaikan #47, 5 kelompok ablation, 3 seed & LOPO #1 | `models/122450129/catatan.md` | Wajib |
| 3 | `metrics.json` | `.json` | Hasil evaluasi baku validasi (`n_test=0`) | `results/122450129/metrics.json` | Wajib |
| 4 | `pred_val.npy` | `.npy` | Prediksi 112 klip validasi | `results/122450129/pred_val.npy` | Wajib |
| 5 | `training_log.json` | `.json` | Log parameter (45.636) & latensi CPU | `results/122450129/training_log.json` | Wajib |
| 6 | `seeds_summary.json` | `.json` | Ringkasan 3 seed mean ± std | `results/122450129/seeds_summary.json` | Wajib |
| 7 | `122450129.md` | `.md` | Laporan perorangan Sprint 2 (≤ 1.200 kata) | `reports/individu/122450129.md` | Wajib |

## Berkas yang DILARANG Diunggah
- Foto/citra mentah (`data/tim07_web-*/kamera/*.jpg`), arsip sensor besar, `data/pose_sesi_16nov.npz`, `data/fitur_piksel_non_uji_16nov.npz`, `data/pose_landmarker_lite.task`, `*.pt/*.pth`, `.venv/`, `__pycache__/`, maupun token/sandi.
- Jangan mengubah `src/common/` dan jangan menghapus `sprint/sprint-1/`.

## Perintah Git untuk Commit & Push
```bash
git checkout 122450129/sprint-2
git add models/122450129/run.py models/122450129/catatan.md results/122450129/ reports/individu/122450129.md
git commit -m "feat(122450129): penyempurnaan CNN GroupNorm+clamp, ablation >=2, dan 3 seed (#20)"
git push -u origin 122450129/sprint-2
```

Setelah push berhasil, buka Pull Request ke `main` di https://github.com/Viramhrani/capstone-dl-tim-7/pulls lalu salin tautan PR asli ke komentar kartu `#20` di Workbench.
