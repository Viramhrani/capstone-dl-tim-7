# Panduan Lengkap Backlog `#23` — [AE] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir

- **Penanggung Jawab:** Monica Patricia Tanjung (`123450073`) — *Jalur Autoencoder (AE) & Penjaga Data*
- **Tenggat Workbench:** `7 Desember 2026` · **Bobot:** `5` poin
- **Cabang Git Disarankan:** `123450073/sprint-2`
- **Aturan Wajib Sprint 2:** Data uji holdout `P07–P08` **DILARANG** disentuh (`n_test = 0`, jangan jalankan `--final`), `data_hash = 6ba5043ae5c45b7be5631417843f7733`, dan dilarang menampilkan foto wajah partisipan.

---

### 1. Apa maksud tugas ini?
Menyempurnakan `TemporalAEKlasifikasi` (`models/123450073/run.py`) untuk memperbaiki kelemahan Sprint 1 (`BatchNorm1d` + lonjakan `val_recon_mse = 12,56` di `#47`), menjalankan minimal 2 ablation (`A0 vs A1`, `BatchNorm vs GroupNorm+clamp`, bobot rekonstruksi `0/0,15/0,30`, dimensi laten `8/12/24`), dan melatih 3 seed (`1, 2, 3`) tanpa menyentuh holdout `P07–P08`.

### 2. Mengapa tugas ini harus dilakukan?
Membuktikan bahwa Autoencoder sangat ringan (`11.932` param) mampu menyamai akurasi model yang 3–4× lebih besar setelah normalisasi per sampel diterapkan, sekaligus menyediakan skor MSE rekonstruksi sebagai diagnostik kualitas pose.

### 3. Apa yang harus disiapkan?
Protokol L2 (`#25`), lingkungan Python 3.11 (`requirements.txt`), data primer 16 Nov di `data/`.

### 4. File apa yang harus dibuka?
`models/123450073/run.py`, `models/123450073/catatan.md`, `results/123450073/metrics.json`, `results/123450073/seeds_summary.json`, dan `reports/individu/123450073.md`.

### 5. Bagaimana langkah pengerjaannya?
Lihat panduan langkah demi langkah terperinci pada `LANGKAH_PENGERJAAN.md` di folder ini.

### 6. Tools atau aplikasi apa yang digunakan?
Python 3.11, PyTorch, NumPy, `pytest`, Git/GitHub, Workbench ITERA.

### 7. Kode Python apa yang harus dijalankan?
```bash
python models/123450073/run.py --seed 1
python models/123450073/run.py --seed 2
python models/123450073/run.py --seed 3
python -m src.protokol.jalankan_ablasi_sprint2
```

### 8. Apa hasil yang harus diperoleh?
- **3-Seed Final (`GroupNorm(4) + latent=12 + w=0,15 + clamp(±10)`, `11.932` param — teringan!):** Seed 1 `0,9819`, Seed 2 `0,9719`, Seed 3 `0,9819` → **`val_macro_f1 = 0,9786 ± 0,0047`**, `val_acc = 0,9792 ± 0,0042`, voting **`14/14` (`1,0000`)**, latensi **`2,29 ms/klip`**, `n_test = 0`.
- **Perbaikan `#47` dramatis:** F1 seed 1 naik **`+0,0569`** (`0,9250 → 0,9819`) dan `val_recon_mse` turun **15,6×** (`12,5607 → 0,8056`).
- **LOPO-CV 6 non-uji:** **`0,9705 ± 0,0396`** (**#3 di tim**, mengalahkan Non-DL RF `0,9639`).
- **Ablation (`seed=1`):** `A0 (0,2688) → A1 (0,9819)`; `w=0,00` (`MSE 1,1065`) vs `w=0,15` (`MSE 0,8056`) vs `w=0,30` (`MSE 0,8009`); `latent=8` (`0,9831`, `10.672` param) vs `latent=24` (`0,9831`, `15.712` param).

### 9. Bagaimana memeriksa hasilnya?
Cek `results/123450073/metrics.json`, `seeds_summary.json`, dan `training_log.json`: pastikan `val_recon_mse < 1,0`, `data_hash == 6ba5043ae5c45b7be5631417843f7733`, `n_test == 0`.

### 10. Bagaimana menyimpan pekerjaan?
Simpan di `models/123450073/`, `results/123450073/`, `reports/individu/123450073.md`, serta salinan artefak di `hasil_pekerjaan/`.

### 11. Apa yang harus diunggah ke GitHub?
Daftar lengkap berkas dan perintah Git tersedia pada `FILE_YANG_HARUS_DI_GITHUB.md` di folder ini.

### 12. Apa yang harus ditautkan di komentar Workbench?
Tempel URL PR cabang `123450073/sprint-2`, tautan `models/123450073/catatan.md`, dan `results/123450073/metrics.json`. *(Gunakan draf siap pakai pada `KOMENTAR_WORKBENCH.md`.)*

### 13. Kapan tugas dianggap selesai?
1) Minimal 2 ablation tercatat di `models/123450073/catatan.md`. 2) Konfigurasi akhir dijalankan seed 1, 2, 3; `metrics.json` valid (`n_test = 0`, `data_hash` seragam). 3) PR diajukan ke `main` & kartu melewati `Dikerjakan → Review`.
