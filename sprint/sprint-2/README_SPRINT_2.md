# Paket Lengkap Pengerjaan Sprint 2 — Tim 7 (`Ruang Gerak` · Ruang Cerdas 5 Volt)

**Sumber Instruksi Resmi:** Workbench ITERA (`https://sd.itera.ac.id/workbench/capstone/tim/tim_61f8f0b37084`)  
**Repositori GitHub:** https://github.com/Viramhrani/capstone-dl-tim-7  
**Cabang Kerja Lokal Sprint 2:** `122450129/sprint-2` *(berbasis `origin/main` commit `f2a32d8` — seluruh pekerjaan Sprint 1 di `sprint/sprint-1/` utuh tanpa diubah/dihapus)*  
**Status Data Tim:** **L2** (`data_hash = 6ba5043ae5c45b7be5631417843f7733`, holdout `P07–P08` tersegel `n_test = 0`)

---

## 1. Tujuan & Ruang Lingkup Sprint 2

Sesuai instruksi resmi 10 kartu backlog Workbench (`#20`–`#29`, total `41` poin, periode `7–9 Des 2026`, Log Sprint tutup **`10 Des 2026, 23.59 WIB`**):
1. **Memperkuat protokol `L2` (`#25`):** Memastikan koreksi geser `28,0–46,0 s` dan pembuangan 8 ekor blok dipakai seragam oleh semua jalur, menyediakan sakelar `A0 vs A1`, uji mutu geser independen (`python -m src.protokol.mutu`), pengujian `pytest`, dan acuan hitungan repetisi (`data/acuan_hitungan.csv`) tanpa memakai angka instruksi `10` dan tanpa menyentuh holdout `P07–P08`.
2. **DoD A — Penyempurnaan, Ablation ≥ 2, & Tiga Seed (`#20`–`#24`, `#26`):** Menyempurnakan setiap jalur dari temuan Sprint 1 (termasuk menyembuhkan anomali `#47` lewat `BatchNorm1d → GroupNorm + clamp(±10)` pada CNN & AE), menjalankan minimal 2 ablation (wajib `A0 vs A1` + `P0 vs P1` + arsitektur/fitur + `LOPO-CV` 6 non-uji), serta menjalankan **3 seed (`1, 2, 3`)** pada konfigurasi akhir lewat `python run_all.py --seeds 1 2 3`.
3. **DoD B-min — Purwarupa Inferensi (`#27`):** Memilih jalur terbaik berdasarkan akurasi + latensi/ukuran + privasi (**hibrida `1D-CNN GroupNorm ONNX` + `deteksi puncak sudut pose R1`**), mengekspor ONNX (`184,19 KB`, `0,606 ms/klip`), mencatat bottleneck MediaPipe (`138,7 ms/frame`), dan menampilkan 5 contoh validasi tanpa wajah di `README.md`.
4. **Draf Portofolio, Laporan Tim, & `AI_LOG.md` (`#28`, `#29`):** Merapikan repo, memperbarui `README.md` (termasuk `Cara menjalankan ulang`), menguji dari klon bersih, menyiapkan impor draf Portofolio (`https://sd.itera.ac.id/portofolio/`), mengisi Sprint Goal & Log Sprint 4/4, melengkapi `reports/tim.md` (6 bagian) dan `AI_LOG.md` (4/4 anggota). *(Catatan: Sprint 2 **tidak wajib video Demo Sprint**.)*

---

## 2. Pembagian Peran & Daftar 10 Backlog Resmi Sprint 2

| No. | Backlog | Penanggung Jawab | Poin | Tenggat | Folder Panduan Lengkap |
|---:|---|---|---:|---|---|
| `#25` | Koreksi protokol Sprint 1 dipakai semua jalur: `src/protokol` dan `PROTOKOL.md` | **Monica** (`123450073`) | 3 | **6 Des** | `03_MONICA_AE/25_KOREKSI_PROTOKOL_DAN_ACUAN_HITUNGAN/` |
| `#20` | `[CNN] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir` | **Vira** (`122450129`) | 5 | 7 Des | `04_VIRA_CNN/20_CNN_PENYEMPURNAAN_ABLATION_3SEED/` |
| `#21` | `[RNN] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir` | **Arya** (`123450063`) | 5 | 7 Des | `01_ARYA_RNN/21_RNN_PENYEMPURNAAN_ABLATION_3SEED/` |
| `#22` | `[Transformer] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir` | **Salsabila** (`123450070`) | 5 | 7 Des | `02_SALSABILA_TRANSFORMER/22_TRANSFORMER_PENYEMPURNAAN_ABLATION_3SEED/` |
| `#23` | `[AE] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir` | **Monica** (`123450073`) | 5 | 7 Des | `03_MONICA_AE/23_AE_PENYEMPURNAAN_ABLATION_3SEED/` |
| `#24` | Pembanding non-DL: ablation dan tiga seed pada protokol Sprint 2 | **Salsabila** (`123450070`) | 3 | 7 Des | `02_SALSABILA_TRANSFORMER/24_PEMBANDING_NON_DL_ABLATION_3SEED/` |
| `#26` | Merge semua jalur dan `python run_all.py --seeds 1 2 3` menghasilkan tabel komparasi | **Salsabila** (`123450070`, *integrator*) | 3 | 8 Des | `02_SALSABILA_TRANSFORMER/26_INTEGRASI_MERGE_RUN_ALL_3SEED/` |
| `#27` | Purwarupa B-min: jalur terpilih diekspor, ukuran dan latensi dicatat, 3–5 contoh inferensi | **Arya** (`123450063`) | 5 | 8 Des | `01_ARYA_RNN/27_PURWARUPA_BMIN_ONNX_LATENSI/` |
| `#28` | Rapikan repo tim menjadi draf Portofolio di `sd.itera.ac.id/portofolio` yang bisa dijalankan ulang | **Salsabila** (`123450070`, *integrator*) | 5 | 9 Des | `02_SALSABILA_TRANSFORMER/28_RAPIKAN_REPO_DRAF_PORTOFOLIO/` |
| `#29` | Sprint Goal Sprint 2, Log Sprint, laporan `reports/tim.md`, dan `AI_LOG.md` | **Vira** (`122450129`) | 2 | 9 Des | `04_VIRA_CNN/29_KOORDINASI_SPRINT_GOAL_LOG_LAPORAN_AI_LOG/` |

---

## 3. Ringkasan Hasil Teknis Sprint 2 (Terverifikasi Lokal)

| Jalur | Val Macro-F1 (3-Seed `mean ± std`) | LOPO-CV 6 Non-Uji (`mean ± std`) | Voting Kondisi | Ablation `A0 → A1` | Parameter / Simpul | Latensi CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline Starter (MLP) | `0,8651 ± 0,0145` | — | 13/14 | — | — | — |
| Pembanding Non-DL (RF) | `0,9883 ± 0,0115` | `0,9639 ± 0,0494` | 14/14 | `0,1396 → 0,9726` | 3.240 | 103,33 |
| **CNN (`122450129` — Vira)** | `0,9788 ± 0,0086` | **`0,9748 ± 0,0333`** | **14/14** | `0,2149 → 0,9725` | 45.636 | 3,35 *(ONNX `0,61`)* |
| **RNN (`123450063` — Arya)** | `0,9747 ± 0,0092` | `0,9610 ± 0,0365` | **14/14** | `0,2391 → 0,9805` | 37.572 | 21,66 |
| **Transformer (`123450070` — Salsabila)** | **`0,9849 ± 0,0043`** | `0,9722 ± 0,0427` | **14/14** | `0,2567 → 0,9819` | 32.692 | 3,31 |
| **AE (`123450073` — Monica)** | `0,9786 ± 0,0047` | `0,9705 ± 0,0396` | **14/14** | `0,2688 → 0,9819` | **11.932** | **2,29** |

- **Uji Mutu & Geser (`src.protokol.mutu`):** **LULUS** (`korelasi -0,0086 → +0,7993`, `Cohen's d = 1,8767`).
- **Pengujian Unit (`python -m pytest -q`):** **`22/22` PASS**.
- **Hitung Repetisi (`src.tim.hitung_repetisi`):** `MAE` turun dari `5,643` (naif 10) dan `4,214` (`R0`) → **`1,143` (`R1`)** pada 14 kondisi validasi `data/acuan_hitungan.csv`.
- **Purwarupa B-min (`purwarupa/`):** `TemporalCNN GroupNorm ONNX` (`184,19 KB`, `0,606 ms/klip`, `100%` ekuivalen PyTorch) + `R1` (`~3,00 ms`) + catatan bottleneck MediaPipe `138,7 ms/frame` → **`14/14` kelas validasi benar**.

---

## 4. Peta Berkas Folder `sprint/sprint-2/`

- `README_SPRINT_2.md` — Ringkasan utama & hasil terverifikasi Sprint 2 (berkas ini).
- `STATUS_BACKLOG_SPRINT_2.md` — Status aktual 10 kartu (`#20`–`#29`), kendala, & langkah lanjutan.
- `LOG_SPRINT_2.md` — Log aktivitas aktual Sprint 2 + teks siap tempel 4 anggota untuk Workbench (`≤ 600` karakter).
- `DEMO_SPRINT_2.md` — Klarifikasi resmi *tanpa demo wajib*, panduan Uji Purwarupa 9 Des, & persiapan Wawancara B1.
- `00_PANDUAN_UMUM/` — `INSTRUKSI_SPRINT_2.md`, `PEMBAGIAN_TUGAS.md`, `GITHUB_CHECKLIST.md`, `buat_grafik_sprint2.py`.
- `01_ARYA_RNN/`, `02_SALSABILA_TRANSFORMER/`, `03_MONICA_AE/`, `04_VIRA_CNN/` — Folder lengkap per nomor backlog berisi `README.md` (13 poin), `LANGKAH_PENGERJAAN.md`, `FILE_YANG_HARUS_DI_GITHUB.md`, `KOMENTAR_WORKBENCH.md`, dan `hasil_pekerjaan/`.
