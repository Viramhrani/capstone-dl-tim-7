# GitHub Checklist Sprint 2 — Tim 7 (`Viramhrani/capstone-dl-tim-7`)

**Status saat ini:** Seluruh berkas Sprint 2 telah dibuat dan diverifikasi secara lokal pada cabang kerja **`122450129/sprint-2`** (berbasis `origin/main` `f2a32d8`). **Belum di-push ke `origin/main`** agar setiap anggota dapat mengajukan Pull Request melalui cabang & akun GitHub masing-masing sesuai aturan penilaian `B3 proses` dan kartu `#20`–`#26`.

---

## 1. Aturan Wajib GitHub Sprint 2
1. **DILARANG push data mentah / wajah / berkas besar:** `data/tim07_sesi-*`, `data/tim07_web-*`, `data/pose_sesi_16nov.npz`, `data/fitur_piksel_non_uji_16nov.npz`, `data/pose_landmarker_lite.task`, `*.pt`, `*.pth`, `*.ckpt`, `.venv/`, `__pycache__/`, `.pytest_cache/` (sudah dilindungi `.gitignore`).
2. **DILARANG mengubah `src/common/`** (`0` baris diff terverifikasi) dan **DILARANG menghapus/mengubah `sprint/sprint-1/`**.
3. **Wajib lewat Pull Request & Review:** Setiap anggota push ke cabang `<nim>/sprint-2`, membuka PR ke `main`, dan mereview minimal 1 PR rekan.

---

## 2. Daftar Lengkap Berkas Wajib Push per Anggota & Backlog

| No. | Pemilik | Backlog | Lokasi Repository | Fungsi | Status Lokal | Status GitHub |
|---:|---|---|---|---|---|---|
| 1 | Monica (`123450073`) | `#25` | `src/protokol/data.py`, `mutu.py`, `PROTOKOL.md`, `jalankan_ablasi_sprint2.py` | Protokol L2, sakelar `A0/A1`, LOPO non-uji, uji geser | Siap & Lulus | Menunggu PR `123450073/sprint-2` |
| 2 | Monica (`123450073`) | `#25` | `tests/test_protokol_sprint2.py`, `data/acuan_hitungan.csv`, `reports/mutu-data.md`, `.gitignore` | `22/22` pytest PASS, acuan 14 kondisi val, laporan mutu | Siap & Lulus | Menunggu PR `123450073/sprint-2` |
| 3 | Monica (`123450073`) | `#23` | `models/123450073/run.py`, `catatan.md`, `results/123450073/*`, `reports/individu/123450073.md` | Model AE GroupNorm, ablation, 3-seed `metrics.json` & `seeds_summary.json` | Siap & Lulus | Menunggu PR `123450073/sprint-2` |
| 4 | Vira (`122450129`) | `#20` | `models/122450129/run.py`, `catatan.md`, `results/122450129/*`, `reports/individu/122450129.md` | Model CNN GroupNorm, ablation, 3-seed `metrics.json` & `seeds_summary.json` | Siap & Lulus | Menunggu PR `122450129/sprint-2` |
| 5 | Vira (`122450129`) | `#29` | `reports/tim.md`, `reports/grafik_sprint2_ringkasan.png`, `AI_LOG.md`, `sprint/sprint-2/` | Laporan tim 6 bagian, grafik tanpa wajah, `AI_LOG.md` 4/4, paket Sprint 2 | Siap & Lulus | Menunggu PR `122450129/sprint-2` |
| 6 | Arya (`123450063`) | `#21` | `models/123450063/run.py`, `catatan.md`, `results/123450063/*`, `reports/individu/123450063.md` | Model RNN Bi-GRU, ablation, 3-seed `metrics.json` & `seeds_summary.json` | Siap & Lulus | Menunggu PR `123450063/sprint-2` |
| 7 | Arya (`123450063`) | `#27` | `purwarupa/ekspor_bmin.py`, `inferensi.py`, `model_klasifikasi.onnx` (`184 KB`), `normalisasi.json`, `ringkasan_bmin.json` | Artefak Purwarupa B-min ONNX + inferensi 5 contoh validasi | Siap & Lulus | Menunggu PR `123450063/sprint-2` |
| 8 | Salsabila (`123450070`) | `#22`, `#24` | `models/123450070/*`, `results/123450070/*`, `src/pembanding/*`, `src/tim/*`, `results/pembanding_rf/*`, `results/hitung_repetisi/*`, `reports/individu/123450070.md` | Transformer, Non-DL RF/SVM, hitung repetisi `R0/R1`, 3-seed & ablation | Siap & Lulus | Menunggu PR `123450070/sprint-2` |
| 9 | Salsabila (`123450070`) | `#26`, `#28` | `run_all.py`, `src/protokol/analisis.py`, `README.md`, `requirements.txt`, `reports/hasil_komparasi.md`, `analisis_kesalahan.*`, `hasil_ablasi_sprint2.md`, `hasil_hitung_repetisi.md`, `results/baseline/*`, `results/ablation_sprint2/*` | Integrasi 3-seed, diagnostik pasangan sulit, README Portofolio, dep terkunci | Siap & Lulus | Menunggu PR `123450070/sprint-2` |

---

## 3. Verifikasi Sebelum Commit & Push
```bash
git status
git diff --stat main -- src/common/ sprint/sprint-1/   # WAJIB kosong!
python -m src.protokol.mutu
python -m pytest -q
```
