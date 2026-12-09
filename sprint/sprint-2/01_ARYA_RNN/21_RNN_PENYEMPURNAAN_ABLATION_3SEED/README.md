# Panduan Lengkap Backlog `#21` — [RNN] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir

- **Penanggung Jawab:** Arya Muda Siregar (`123450063`) — *Jalur RNN (Bi-GRU) & Reproduksi*
- **Tenggat Workbench:** `7 Desember 2026` · **Bobot:** `5` poin
- **Cabang Git Disarankan:** `123450063/sprint-2`
- **Aturan Wajib Sprint 2:** Data uji holdout `P07–P08` **DILARANG** disentuh (`n_test = 0`, jangan jalankan `--final`), `data_hash = 6ba5043ae5c45b7be5631417843f7733`, dan dilarang menampilkan foto wajah partisipan.

---

### 1. Apa maksud tugas ini?
Menyempurnakan model RNN Bidirectional GRU (`models/123450063/run.py`) dari temuan Sprint 1, menjalankan minimal dua eksperimen ablation (wajib `A0 vs A1` sebelum/sesudah koreksi `28–46 s` + `P0 vs P1` + `Bi vs Uni` + `MeanMax vs h_last` + `12 sudut`), lalu melatih konfigurasi akhir dengan **3 seed (`1, 2, 3`)** dan melaporkan `rerata ± simpangan baku` tanpa menyentuh data uji holdout `P07–P08`.

### 2. Mengapa tugas ini harus dilakukan?
Untuk membuktikan stabilitas model RNN lintas seed dan lintas partisipan (`LOPO-CV`), serta menunjukkan secara kuantitatif mengapa `MeanMax pooling` dan representasi titik pose MediaPipe jauh lebih unggul daripada `h_last` atau piksel mentah.

### 3. Apa yang harus disiapkan?
Python 3.11 dengan paket dari `requirements.txt`, berkas data lokal `data/label_sesi_16nov.csv` & `data/pose_sesi_16nov.npz` (`data_hash = 6ba5043ae5c45b7be5631417843f7733`), serta cabang Git `123450063/sprint-2` berbasis `main` terbaru.

### 4. File apa yang harus dibuka?
`models/123450063/run.py`, `models/123450063/catatan.md`, `results/123450063/metrics.json`, `results/123450063/seeds_summary.json`, dan `reports/individu/123450063.md`.

### 5. Bagaimana langkah pengerjaannya?
Lihat panduan langkah demi langkah terperinci pada `LANGKAH_PENGERJAAN.md` di folder ini.

### 6. Tools atau aplikasi apa yang digunakan?
Python 3.11, PyTorch (`torch==2.15.0+cpu`), NumPy, `pytest`, Git/GitHub, dan Workbench ITERA.

### 7. Kode Python apa yang harus dijalankan?
```bash
python models/123450063/run.py --seed 1
python models/123450063/run.py --seed 2
python models/123450063/run.py --seed 3
python -m src.protokol.jalankan_ablasi_sprint2
```

### 8. Apa hasil yang harus diperoleh?
- **3-Seed Final (`Bi-GRU + LayerNorm + MeanMax + clamp(±10)`, `37.572` param):** Seed 1 `0,9805`, Seed 2 `0,9618`, Seed 3 `0,9819` → **`val_macro_f1 = 0,9747 ± 0,0092`**, `val_acc = 0,9762 ± 0,0084`, voting kondisi **`14/14` (`1,0000`)**, latensi `17,16–21,66 ms/klip`, `n_test = 0`.
- **LOPO-CV 6 non-uji (`P01–P06`):** **`0,9610 ± 0,0365`**.
- **Ablation (`seed=1`):** `A0 (0,2391) → A1 (0,9805)` (`+0,7414`); `P0 piksel (0,8718) → P1 pose (0,9805)` (`+0,1087`); `h_last (0,9472)` vs `MeanMax (0,9805)` (`+0,0333`); `Uni-GRU (0,9909, 18.948 param, 9,93 ms)`; `12 sudut (0,9896)`.

### 9. Bagaimana memeriksa hasilnya?
Buka `results/123450063/metrics.json` dan `seeds_summary.json`: pastikan `data_hash == 6ba5043ae5c45b7be5631417843f7733`, `n_test == 0`, dan `models/123450063/catatan.md` memuat tabel ablation lengkap dengan kesimpulan satu kalimat.

### 10. Bagaimana menyimpan pekerjaan?
Simpan seluruh kode & hasil di lokasi resmi repo (`models/123450063/`, `results/123450063/`, `reports/individu/123450063.md`) serta salinan artefak ringkasan di `hasil_pekerjaan/` folder ini.

### 11. Apa yang harus diunggah ke GitHub?
Daftar lengkap berkas dan perintah Git tersedia pada `FILE_YANG_HARUS_DI_GITHUB.md` di folder ini.

### 12. Apa yang harus ditautkan di komentar Workbench?
Tempel URL Pull Request cabang `123450063/sprint-2`, tautan `models/123450063/catatan.md`, dan `results/123450063/metrics.json` setelah berhasil di-push ke GitHub. *(Gunakan draf siap pakai pada `KOMENTAR_WORKBENCH.md`.)*

### 13. Kapan tugas dianggap selesai?
1) Minimal 2 ablation tercatat di `models/123450063/catatan.md` (tabel varian, metrik, kesimpulan satu kalimat). 2) Konfigurasi akhir dijalankan seed 1, 2, 3; `results/123450063/metrics.json` valid (`n_test = 0`) dengan `data_hash` sama dengan `MANIFEST.json`. 3) PR diajukan ke `main`, di-review rekan, dan kartu melewati `Dikerjakan → Review` di Workbench.
