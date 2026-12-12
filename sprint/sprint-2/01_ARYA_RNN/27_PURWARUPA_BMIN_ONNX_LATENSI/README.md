# Panduan Lengkap Backlog `#27` — Purwarupa B-min: jalur terpilih diekspor, ukuran dan latensi dicatat, 3–5 contoh inferensi

- **Penanggung Jawab:** Arya Muda Siregar (`123450063`) — *Reproduksi & Purwarupa B-min*
- **Tenggat Workbench:** `8 Desember 2026` · **Bobot:** `5` poin
- **Cabang Git Disarankan:** `123450063/sprint-2`
- **Aturan Wajib Sprint 2:** Data uji holdout `P07–P08` **DILARANG** disentuh (`n_test = 0`, jangan jalankan `--final`), `data_hash = 6ba5043ae5c45b7be5631417843f7733`, dan dilarang menampilkan foto wajah partisipan.

---

### 1. Apa maksud tugas ini?
Membangun Purwarupa B-min (DoD B wajib): memilih jalur terbaik berdasarkan akurasi 3-seed/LOPO-CV, ukuran (KB), latensi CPU (ms), dan privasi; mengekspor model ke ONNX; menggabungkannya dengan penaksir hitung repetisi pose `R1`; mencatat biaya komputasi termasuk MediaPipe Pose; serta menampilkan 5 contoh inferensi validasi (`P05–P06`, tanpa wajah & tanpa holdout) di `README.md` dan `reports/tim.md`.

### 2. Mengapa tugas ini harus dilakukan?
Membuktikan sistem Tim 7 siap dijalankan secara mandiri di laptop Meja 5 Volt (klasifikasi latihan + hitung repetisi) dengan artefak kecil, cepat, dan ramah privasi tanpa perlu PyTorch saat inferensi.

### 3. Apa yang harus disiapkan?
Hasil 3-seed & LOPO-CV seluruh jalur selesai, `onnx==1.23.2` dan `onnxruntime==1.31.1` terpasang, serta `data/pose_sesi_16nov.npz` & `data/acuan_hitungan.csv` tersedia.

### 4. File apa yang harus dibuka?
`purwarupa/ekspor_bmin.py`, `purwarupa/inferensi.py`, `purwarupa/ringkasan_bmin.json`, `purwarupa/normalisasi.json`, `README.md`, dan `reports/tim.md`.

### 5. Bagaimana langkah pengerjaannya?
Lihat panduan langkah demi langkah terperinci pada `LANGKAH_PENGERJAAN.md` di folder ini.

### 6. Tools atau aplikasi apa yang digunakan?
Python 3.11, PyTorch ONNX Exporter, `onnx`, `onnxruntime`, `scipy`, MediaPipe Pose benchmark.

### 7. Kode Python apa yang harus dijalankan?
```bash
python purwarupa/ekspor_bmin.py --jalur cnn --seed 1 --mediapipe-ms-per-frame 138.7
python purwarupa/inferensi.py --kondisi 3 6 43 45 47
python purwarupa/inferensi.py --semua-validasi
```

### 8. Apa hasil yang harus diperoleh?
- **Jalur B-min Terpilih (Hibrida):** `TemporalCNN GroupNorm (122450129)` ONNX (#1 LOPO-CV `0,9748 ± 0,0333`, 3-seed `0,9788 ± 0,0086`, `14/14`) + `src/tim/hitung_repetisi.py` (`R1`, MAE `1,143` vs `R0 4,214`).
- **Ukuran Artefak:** `purwarupa/model_klasifikasi.onnx` = **`184,19 KB`** + `normalisasi.json` `2,19 KB` = **`186,38 KB` total**.
- **Ekuivalensi Numerik PyTorch vs ONNX:** **`100,0%` cocok** pada `112` klip validasi (`max_diff = 1e-6`).
- **Latensi CPU:** ONNX 1 klip **`0,606 ms`** (~170× lebih cepat dari RF `103,33 ms`), hitung puncak `R1` **`~3,00 ms`**, dan *bottleneck* MediaPipe Pose terukur **`138,7 ms/frame`** pada `640×480` (disarankan `5 fps` live).
- **5 Contoh Validasi (`#3, #6, #43, #45, #47`, tanpa wajah):** `5/5` kelas benar (`#3`: 6 vs 6; `#6`: 8 vs 9; `#43`: 1 vs 1; `#45`: 21 vs 18; `#47`: 6 vs 6); total seluruh validasi **`14/14` benar**.

### 9. Bagaimana memeriksa hasilnya?
Jalankan `python purwarupa/inferensi.py --kondisi 3 6 43 45 47` dan `python -m pytest -q`: pastikan tabel 5 contoh muncul tanpa error dan `test_purwarupa_bmin_onnx_valid` PASS.

### 10. Bagaimana menyimpan pekerjaan?
Simpan artefak di folder `purwarupa/` (ukuran `< 200 KB`, sah di-commit ke Git) dan tabel 5 contoh di `README.md` serta `reports/tim.md`.

### 11. Apa yang harus diunggah ke GitHub?
Daftar lengkap berkas dan perintah Git tersedia pada `FILE_YANG_HARUS_DI_GITHUB.md` di folder ini.

### 12. Apa yang harus ditautkan di komentar Workbench?
Tempel URL PR cabang `123450063/sprint-2`, tautan `purwarupa/inferensi.py`, `purwarupa/model_klasifikasi.onnx`, dan bagian Purwarupa B-min di `README.md`. *(Gunakan draf siap pakai pada `KOMENTAR_WORKBENCH.md`.)*

### 13. Kapan tugas dianggap selesai?
1) Artefak ONNX + `inferensi.py` ada di repo tim. 2) Ukuran (KB) & latensi (ms, termasuk biaya pose) tercatat di `reports/tim.md` & `README.md`. 3) Alasan pemilihan menyebut akurasi + latensi/ukuran + privasi. 4) Tabel 3–5 contoh inferensi validasi (tanpa wajah) ada di `README.md`.
