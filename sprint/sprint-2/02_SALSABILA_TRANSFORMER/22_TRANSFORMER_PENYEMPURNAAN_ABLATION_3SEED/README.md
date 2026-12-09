# Panduan Lengkap Backlog `#22` — [Transformer] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir

- **Penanggung Jawab:** Salsabila Putri Maharani (`123450070`) — *Jalur Transformer & Analis Utama*
- **Tenggat Workbench:** `7 Desember 2026` · **Bobot:** `5` poin
- **Cabang Git Disarankan:** `123450070/sprint-2`
- **Aturan Wajib Sprint 2:** Data uji holdout `P07–P08` **DILARANG** disentuh (`n_test = 0`, jangan jalankan `--final`), `data_hash = 6ba5043ae5c45b7be5631417843f7733`, dan dilarang menampilkan foto wajah partisipan.

---

### 1. Apa maksud tugas ini?
Menyempurnakan `PatchTransformerKlasifikasi` (`models/123450070/run.py`) tanpa membesarkan model (`32.692` param), menjalankan minimal 2 ablation (`A0 vs A1`, `P0 vs P1`, ukuran patch `1/5/10`, `SinPE vs NoPE`, token `12 sudut pose`), serta melatih 3 seed (`1, 2, 3`) pada protokol L2 tanpa menyentuh holdout `P07–P08`.

### 2. Mengapa tugas ini harus dilakukan?
Membuktikan secara empiris mengapa Patchify Transformer kecil pada token pose stabil di data kecil (berbeda dari ViT piksel mentah) serta mengukur kontribusi *positional encoding* dan ukuran patch.

### 3. Apa yang harus disiapkan?
Lingkungan Python 3.11 (`requirements.txt`), data primer 16 Nov di `data/`, cabang `123450070/sprint-2` berbasis `main`.

### 4. File apa yang harus dibuka?
`models/123450070/run.py`, `models/123450070/catatan.md`, `results/123450070/metrics.json`, `results/123450070/seeds_summary.json`, dan `reports/individu/123450070.md`.

### 5. Bagaimana langkah pengerjaannya?
Lihat panduan langkah demi langkah terperinci pada `LANGKAH_PENGERJAAN.md` di folder ini.

### 6. Tools atau aplikasi apa yang digunakan?
Python 3.11, PyTorch, NumPy, `pytest`, Git/GitHub, Workbench ITERA.

### 7. Kode Python apa yang harus dijalankan?
```bash
python models/123450070/run.py --seed 1
python models/123450070/run.py --seed 2
python models/123450070/run.py --seed 3
python -m src.protokol.jalankan_ablasi_sprint2
```

### 8. Apa hasil yang harus diperoleh?
- **3-Seed Final (`Patch=5, SinPE, 1 lapis Pre-Norm, clamp(±10)`, `32.692` param):** Seed 1 `0,9819`, Seed 2 `0,9818`, Seed 3 `0,9909` → **`val_macro_f1 = 0,9849 ± 0,0043`** (**#1 DL split tetap!**), voting kondisi **`14/14` (`1,0000`)**, latensi `3,31 ms/klip`, `n_test = 0`.
- **LOPO-CV 6 non-uji:** **`0,9722 ± 0,0427`** (**#2 di tim**).
- **Ablation (`seed=1`):** `A0 (0,2567) → A1 (0,9819)` (`+0,7252`); `P0 (0,8411) → P1 (0,9819)` (`+0,1408`); `NoPE (0,9639)` vs `SinPE (0,9819)` (`+0,0180`); `Patch=1 (1,0000)` / `Patch=5 (0,9819)` / `Patch=10 (0,9819)`; `12 sudut (0,9725)`.

### 9. Bagaimana memeriksa hasilnya?
Cocokkan `results/123450070/metrics.json` & `seeds_summary.json` (`data_hash = 6ba5043ae5c45b7be5631417843f7733`, `n_test = 0`) dengan tabel di `models/123450070/catatan.md`.

### 10. Bagaimana menyimpan pekerjaan?
Simpan di `models/123450070/`, `results/123450070/`, `reports/individu/123450070.md`, dan salinan ringkasan di `hasil_pekerjaan/`.

### 11. Apa yang harus diunggah ke GitHub?
Daftar lengkap berkas dan perintah Git tersedia pada `FILE_YANG_HARUS_DI_GITHUB.md` di folder ini.

### 12. Apa yang harus ditautkan di komentar Workbench?
Tempel URL PR cabang `123450070/sprint-2`, tautan `models/123450070/catatan.md`, dan `results/123450070/metrics.json`. *(Gunakan draf siap pakai pada `KOMENTAR_WORKBENCH.md`.)*

### 13. Kapan tugas dianggap selesai?
1) Minimal 2 ablation tercatat di `models/123450070/catatan.md`. 2) 3 seed (`1, 2, 3`) dijalankan, `metrics.json` valid & `data_hash` sama (`n_test = 0`). 3) PR diajukan ke `main` & kartu melewati `Dikerjakan → Review`.
