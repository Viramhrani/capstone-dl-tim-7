# Panduan Lengkap Backlog `#24` — Pembanding non-DL: ablation dan tiga seed pada protokol Sprint 2

- **Penanggung Jawab:** Salsabila Putri Maharani (`123450070`) — *Analis Utama (Pembanding Non-DL & Hitung Puncak)*
- **Tenggat Workbench:** `7 Desember 2026` · **Bobot:** `3` poin
- **Cabang Git Disarankan:** `123450070/sprint-2`
- **Aturan Wajib Sprint 2:** Data uji holdout `P07–P08` **DILARANG** disentuh (`n_test = 0`, jangan jalankan `--final`), `data_hash = 6ba5043ae5c45b7be5631417843f7733`, dan dilarang menampilkan foto wajah partisipan.

---

### 1. Apa maksud tugas ini?
Menjalankan pembanding non-DL (`src/pembanding/fitur_sendi_rf.py`) dengan 3 seed (`1, 2, 3`), melakukan minimal satu ablation fitur/bobot/model (`A0 vs A1`, `P0 vs P1`, `12 sudut vs 24 koordinat vs 36 lengkap`, `class_weight`, `RF vs RBF-SVM`), serta membangun pembanding hitung puncak repetisi (`src/tim/hitung_repetisi.py`, `R0 vs R1`) dan mencatatnya di catatan Analis.

### 2. Mengapa tugas ini harus dilakukan?
Memberikan tolok ukur non-DL yang jujur sebagai batas bawah/referensi di tabel komparasi sekaligus menguji apakah non-DL ringan (`RBF-SVM` / deteksi puncak) layak dipakai di Purwarupa B-min.

### 3. Apa yang harus disiapkan?
Protokol L2 (`#25`), `data/acuan_hitungan.csv`, `scikit-learn==1.9.1`, `scipy==1.17.1`.

### 4. File apa yang harus dibuka?
`src/pembanding/fitur_sendi_rf.py`, `src/pembanding/catatan_non_dl.md`, `src/tim/hitung_repetisi.py`, `results/pembanding_rf/metrics.json`, `results/pembanding_rf/seeds_summary.json`, dan `reports/hasil_hitung_repetisi.md`.

### 5. Bagaimana langkah pengerjaannya?
Lihat panduan langkah demi langkah terperinci pada `LANGKAH_PENGERJAAN.md` di folder ini.

### 6. Tools atau aplikasi apa yang digunakan?
Python 3.11, `scikit-learn`, `scipy.signal.find_peaks`, `pytest`.

### 7. Kode Python apa yang harus dijalankan?
```bash
python -m src.pembanding.fitur_sendi_rf --seed 1
python -m src.pembanding.fitur_sendi_rf --seed 2
python -m src.pembanding.fitur_sendi_rf --seed 3
python -m src.tim.hitung_repetisi --acuan data/acuan_hitungan.csv
```

### 8. Apa hasil yang harus diperoleh?
- **Non-DL RF 3 Seed (`180` stat biomekanik):** Seed 1 `0,9726`, Seed 2 `1,0000`, Seed 3 `0,9922` → **`0,9883 ± 0,0115`** (`14/14`, `103,33 ms/klip`), tetapi **LOPO-CV 6 non-uji `0,9639 ± 0,0494`** (di bawah CNN `0,9748`, TRF `0,9722`, AE `0,9705`).
- **Baseline Starter MLP 3 Seed:** **`0,8651 ± 0,0145`**.
- **Ablation Non-DL (`seed=1`):** `A0 (0,1396) → A1 (0,9726)`; `P0 (0,6863) → P1 (0,9726)`; `cw=balanced (0,9831)`; `24 koord (0,9896)`; `12 sudut (0,9545)`; `RBF-SVM` ringan `4,38–4,57 ms` (`0,8554–0,9223`, LOPO `0,9270`).
- **Hitung Repetisi (`R0` vs `R1`, 14 kondisi val):** MAE turun dari `5,643` (naif 10) & `4,214` (`R0`) → **`1,143` (`R1`, `-72,9%`)**.

### 9. Bagaimana memeriksa hasilnya?
Cek `results/pembanding_rf/seeds_summary.json`, `results/baseline/seeds_summary.json`, `src/pembanding/catatan_non_dl.md`, dan `reports/hasil_hitung_repetisi.md`; pastikan angka non-DL tampil di `reports/hasil_komparasi.md`.

### 10. Bagaimana menyimpan pekerjaan?
Simpan di `src/pembanding/`, `src/tim/`, `results/pembanding_rf/`, `results/hitung_repetisi/`, dan `reports/hasil_hitung_repetisi.md`.

### 11. Apa yang harus diunggah ke GitHub?
Daftar lengkap berkas dan perintah Git tersedia pada `FILE_YANG_HARUS_DI_GITHUB.md` di folder ini.

### 12. Apa yang harus ditautkan di komentar Workbench?
Tempel URL PR `123450070/sprint-2`, `src/pembanding/catatan_non_dl.md`, `results/pembanding_rf/metrics.json`, dan `reports/hasil_hitung_repetisi.md`. *(Gunakan draf siap pakai pada `KOMENTAR_WORKBENCH.md`.)*

### 13. Kapan tugas dianggap selesai?
1) `results/pembanding_rf/metrics.json` & `results/baseline/metrics.json` valid untuk 3 seed (`1, 2, 3`). 2) Ablation non-DL tercatat di `src/pembanding/catatan_non_dl.md`. 3) Angka non-DL & baseline tercantum di tabel komparasi `reports/hasil_komparasi.md`.
