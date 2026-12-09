# Panduan Lengkap Backlog `#20` — [CNN] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir

- **Penanggung Jawab:** Vira Putri Maharani (`122450129`) — *Jalur CNN & Koordinator Tim*
- **Tenggat Workbench:** `7 Desember 2026` · **Bobot:** `5` poin
- **Cabang Git Disarankan:** `122450129/sprint-2`
- **Aturan Wajib Sprint 2:** Data uji holdout `P07–P08` **DILARANG** disentuh (`n_test = 0`, jangan jalankan `--final`), `data_hash = 6ba5043ae5c45b7be5631417843f7733`, dan dilarang menampilkan foto wajah partisipan.

---

### 1. Apa maksud tugas ini?
Menyempurnakan `TemporalCNN` (`models/122450129/run.py`) untuk menutup kegagalan Sprint 1 di Kondisi `#47` (`BatchNorm1d → GroupNorm(8) + clamp(±10)`), menjalankan minimal 2 ablation (`A0 vs A1`, `P0 vs P1`, `BatchNorm vs GroupNorm`, `dilation (1,2,4) vs (1,1,1)`, `12 sudut pose`), serta melatih 3 seed (`1, 2, 3`) dan LOPO-CV 6 non-uji tanpa menyentuh holdout `P07–P08`.

### 2. Mengapa tugas ini harus dilakukan?
Membuktikan perbaikan akar masalah z-score lintas-partisipan sekaligus mengevaluasi kelayakan CNN sebagai pengklasifikasi utama Purwarupa B-min (`#27`).

### 3. Apa yang harus disiapkan?
Protokol L2 (`#25`), lingkungan Python 3.11 (`requirements.txt`), data primer 16 Nov di `data/`, cabang `122450129/sprint-2`.

### 4. File apa yang harus dibuka?
`models/122450129/run.py`, `models/122450129/catatan.md`, `results/122450129/metrics.json`, `results/122450129/seeds_summary.json`, dan `reports/individu/122450129.md`.

### 5. Bagaimana langkah pengerjaannya?
Lihat panduan langkah demi langkah terperinci pada `LANGKAH_PENGERJAAN.md` di folder ini.

### 6. Tools atau aplikasi apa yang digunakan?
Python 3.11, PyTorch, NumPy, `pytest`, Git/GitHub, Workbench ITERA.

### 7. Kode Python apa yang harus dijalankan?
```bash
python models/122450129/run.py --seed 1
python models/122450129/run.py --seed 2
python models/122450129/run.py --seed 3
python -m src.protokol.jalankan_ablasi_sprint2
```

### 8. Apa hasil yang harus diperoleh?
- **3-Seed Final (`GroupNorm(8) + clamp(±10) + multi-dilation (1,2,4)`, `45.636` param):** Seed 1 `0,9725`, Seed 2 `0,9730`, Seed 3 `0,9909` → **`val_macro_f1 = 0,9788 ± 0,0086`** (naik `+0,0429` dari Sprint 1!), voting kondisi **`14/14` (`1,0000`)**, latensi PyTorch `3,35 ms` (ONNX **`0,606 ms`**), `n_test = 0`.
- **LOPO-CV 6 non-uji (`P01–P06`):** **`0,9748 ± 0,0333`** (**peringkat #1 terbaik & variansi terendah di Tim 7!** → terpilih untuk Purwarupa B-min `#27`).
- **Ablation (`seed=1`):** `A0 (0,2149) → A1 (0,9725)` (`+0,7576`); `P0 (0,7927) → P1 (0,9725)` (`+0,1798`); `BatchNorm (0,9359) → GroupNorm (0,9451) → GroupNorm+clamp (0,9725)`; `dilation (1,1,1) = 0,9909`; `12 sudut = 0,9816`.

### 9. Bagaimana memeriksa hasilnya?
Cek `results/122450129/metrics.json` & `seeds_summary.json` (`data_hash = 6ba5043ae5c45b7be5631417843f7733`, `n_test = 0`) serta `models/122450129/catatan.md`.

### 10. Bagaimana menyimpan pekerjaan?
Simpan di `models/122450129/`, `results/122450129/`, `reports/individu/122450129.md`, serta salinan ringkasan di `hasil_pekerjaan/`.

### 11. Apa yang harus diunggah ke GitHub?
Daftar lengkap berkas dan perintah Git tersedia pada `FILE_YANG_HARUS_DI_GITHUB.md` di folder ini.

### 12. Apa yang harus ditautkan di komentar Workbench?
Tempel URL PR cabang `122450129/sprint-2`, tautan `models/122450129/catatan.md`, dan `results/122450129/metrics.json`. *(Gunakan draf siap pakai pada `KOMENTAR_WORKBENCH.md`.)*

### 13. Kapan tugas dianggap selesai?
1) Minimal 2 ablation tercatat di `models/122450129/catatan.md`. 2) Konfigurasi akhir dijalankan seed 1, 2, 3; `metrics.json` valid & `data_hash` seragam (`n_test = 0`). 3) PR diajukan ke `main`, di-review rekan, dan kartu melewati `Dikerjakan → Review`.
