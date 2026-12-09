# File yang Harus Diunggah ke GitHub — Backlog `#26` (Salsabila Putri Maharani (Kolab: Vira))

**Repositori Target:** https://github.com/Viramhrani/capstone-dl-tim-7  
**Cabang Kerja Anggota:** `123450070/sprint-2 (lalu merge ke main)`  
**Status Upload Saat Ini:** Siap & terverifikasi lokal pada cabang integrasi `122450129/sprint-2` (**belum di-push ke cabang `123450070/sprint-2 (lalu merge ke main)` / `main`** agar setiap anggota mengunggah lewat akun GitHub miliknya sendiri).

| No. | Nama File | Format | Fungsi | Lokasi Repository | Wajib Upload? |
|---:|---|---|---|---|---|
| 1 | `run_all.py` | `.py` | Orkestrator satu perintah 3 seed untuk semua 6 jalur | `run_all.py` | Wajib |
| 2 | `analisis.py` | `.py` | Analisis kesalahan & diagnostik pasangan kelas sulit | `src/protokol/analisis.py` | Wajib |
| 3 | `hasil_komparasi.md` | `.md` | Tabel komparasi 3 seed (mean ± std) 6 jalur | `reports/hasil_komparasi.md` | Wajib |
| 4 | `analisis_kesalahan.md & .json` | `.md/.json` | Confusion matrix, F1 per kelas, & diagnostik pasangan | `reports/analisis_kesalahan.*` | Wajib |
| 5 | `hasil_ablasi_sprint2.md` | `.md` | Rekap seluruh ablation & LOPO-CV 6 non-uji | `reports/hasil_ablasi_sprint2.md` | Wajib |

## Berkas yang DILARANG Diunggah
- Foto/citra mentah (`data/tim07_web-*/kamera/*.jpg`), arsip sensor besar, `data/pose_sesi_16nov.npz`, `data/fitur_piksel_non_uji_16nov.npz`, `data/pose_landmarker_lite.task`, `*.pt/*.pth`, `.venv/`, `__pycache__/`, maupun token/sandi.
- Jangan mengubah `src/common/` dan jangan menghapus `sprint/sprint-1/`.

## Perintah Git untuk Commit & Push
```bash
# Setelah seluruh PR (#20-#25, #27) di-review & di-merge ke main:
git checkout main && git pull origin main
python run_all.py --seeds 1 2 3
git add run_all.py src/protokol/analisis.py reports/hasil_komparasi.md reports/analisis_kesalahan.md reports/analisis_kesalahan.json results/
git commit -m "chore(#26): integrasi 3 seed run_all.py dan tabel komparasi Sprint 2"
git push origin main
```

Setelah push berhasil, buka Pull Request ke `main` di https://github.com/Viramhrani/capstone-dl-tim-7/pulls lalu salin tautan PR asli ke komentar kartu `#26` di Workbench.
