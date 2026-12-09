# File yang Harus Diunggah ke GitHub — Backlog `#21` (Arya Muda Siregar)

**Repositori Target:** https://github.com/Viramhrani/capstone-dl-tim-7  
**Cabang Kerja Anggota:** `123450063/sprint-2`  
**Status Upload Saat Ini:** Siap & terverifikasi lokal pada cabang integrasi `122450129/sprint-2` (**belum di-push ke cabang `123450063/sprint-2` / `main`** agar setiap anggota mengunggah lewat akun GitHub miliknya sendiri).

| No. | Nama File | Format | Fungsi | Lokasi Repository | Wajib Upload? |
|---:|---|---|---|---|---|
| 1 | `run.py` | `.py` | Model RNN Bi-GRU Sprint 2 dengan clamp(±10) & sakelar ablation | `models/123450063/run.py` | Wajib |
| 2 | `catatan.md` | `.md` | Dokumentasi penyempurnaan, 5 kelompok ablation, 3 seed & LOPO-CV | `models/123450063/catatan.md` | Wajib |
| 3 | `metrics.json` | `.json` | Hasil baku evaluasi validasi (`n_test=0`, `data_hash` konsisten) | `results/123450063/metrics.json` | Wajib |
| 4 | `pred_val.npy` | `.npy` | Prediksi 112 klip validasi untuk `analisis_kesalahan.py` | `results/123450063/pred_val.npy` | Wajib |
| 5 | `training_log.json` | `.json` | Log parameter, latensi CPU, dan konfigurasi model | `results/123450063/training_log.json` | Wajib |
| 6 | `seeds_summary.json` | `.json` | Rekap 3 seed (1, 2, 3) mean ± std | `results/123450063/seeds_summary.json` | Wajib |
| 7 | `123450063.md` | `.md` | Laporan perorangan Sprint 2 (≤ 1.200 kata) | `reports/individu/123450063.md` | Wajib |

## Berkas yang DILARANG Diunggah
- Foto/citra mentah (`data/tim07_web-*/kamera/*.jpg`), arsip sensor besar, `data/pose_sesi_16nov.npz`, `data/fitur_piksel_non_uji_16nov.npz`, `data/pose_landmarker_lite.task`, `*.pt/*.pth`, `.venv/`, `__pycache__/`, maupun token/sandi.
- Jangan mengubah `src/common/` dan jangan menghapus `sprint/sprint-1/`.

## Perintah Git untuk Commit & Push
```bash
git fetch origin
git checkout -B 123450063/sprint-2 origin/main
# Salin berkas hasil dari paket sprint-2/cabang integrasi bila bekerja di perangkat terpisah
git add models/123450063/run.py models/123450063/catatan.md results/123450063/ reports/individu/123450063.md
git commit -m "feat(123450063): penyempurnaan RNN Bi-GRU, ablation >=2, dan 3 seed (#21)"
git push -u origin 123450063/sprint-2
```

Setelah push berhasil, buka Pull Request ke `main` di https://github.com/Viramhrani/capstone-dl-tim-7/pulls lalu salin tautan PR asli ke komentar kartu `#21` di Workbench.
