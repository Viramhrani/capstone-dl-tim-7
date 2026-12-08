# Panduan Lengkap Backlog `#25` — Koreksi protokol Sprint 1 dipakai semua jalur: src/protokol dan PROTOKOL.md

- **Penanggung Jawab:** Monica Patricia Tanjung (`123450073`) — *Penjaga Data & Evaluasi (PRIORITAS TENGGAT 6 DESEMBER!)*
- **Tenggat Workbench:** `6 Desember 2026 (HARI INI)` · **Bobot:** `3` poin
- **Cabang Git Disarankan:** `123450073/sprint-2`
- **Aturan Wajib Sprint 2:** Data uji holdout `P07–P08` **DILARANG** disentuh (`n_test = 0`, jangan jalankan `--final`), `data_hash = 6ba5043ae5c45b7be5631417843f7733`, dan dilarang menampilkan foto wajah partisipan.

---

### 1. Apa maksud tugas ini?
Memastikan koreksi protokol `L2` (`28,0–46,0 s` + buang 8 ekor blok) berada di `src/protokol/`, dipakai semua jalur dengan `data_hash` seragam, menyediakan sakelar satu perintah `A0` (sebelum koreksi) vs `A1` (sesudah koreksi), uji geser independen (`src/protokol/mutu.py`), suite `pytest` anti-kebocoran, `PROTOKOL.md` Sprint 2, acuan hitungan manual `8–16` kondisi validasi (`data/acuan_hitungan.csv`), dan menjaga holdout `P07–P08` tetap tersegel (`n_test = 0`).

### 2. Mengapa tugas ini harus dilakukan?
Menjadi fondasi wajib seluruh eksperimen Sprint 2 (`#20`–`#28`) agar semua anggota membandingkan model pada protokol yang sama, sah secara ilmiah (status `L2`), dan bebas kebocoran data.

### 3. Apa yang harus disiapkan?
Arsip lokal `data/label_sesi_16nov.csv` dan `data/pose_sesi_16nov.npz` (JANGAN ubah data mentah!), `pytest==9.2.0` terpasang.

### 4. File apa yang harus dibuka?
`src/protokol/data.py`, `src/protokol/mutu.py`, `src/protokol/PROTOKOL.md`, `tests/test_protokol_sprint2.py`, `data/acuan_hitungan.csv`, `reports/mutu-data.md`, dan `hasil_pekerjaan/lembar_verifikasi_pose_14_kondisi.png`.

### 5. Bagaimana langkah pengerjaannya?
Lihat panduan langkah demi langkah terperinci pada `LANGKAH_PENGERJAAN.md` di folder ini.

### 6. Tools atau aplikasi apa yang digunakan?
Python 3.11, NumPy, SciPy, `pytest`, Git/GitHub, Workbench ITERA.

### 7. Kode Python apa yang harus dijalankan?
```bash
python -m src.protokol.mutu
python -m pytest -q
python -m src.tim.hitung_repetisi --acuan data/acuan_hitungan.csv
```

### 8. Apa hasil yang harus diperoleh?
- `src/protokol/data.py`: sakelar `koreksi=True/False` & env `PROTOKOL_TANPA_KOREKSI=1` (`A0 vs A1`) + `muat_lopo_non_uji()` (menolak keras holdout `P07–P08`), **`data_hash` tetap identik `6ba5043ae5c45b7be5631417843f7733`**.
- `python -m src.protokol.mutu`: **LULUS** — uji geser independen membuktikan korelasi fisik label–elevasi pergelangan melonjak dari **`-0,0086`** (`A0`) ke **`+0,7993`** (`Cohen's d = 1,8767`, `A1`), dan mengonfirmasi anomali `#47` (`max |z| = 171,76` vs `4,69`).
- `python -m pytest -q`: **`22/22` PASS** (anti-kebocoran, `A0/A1`, LOPO bebas holdout, repetisi, ONNX).
- `data/acuan_hitungan.csv`: seluruh **`14` kondisi validasi `P05–P06`** tercatat dengan tipe gerak (`siklus_berulang` vs `tahan_isometrik`) dan draf audit kurva pose (`lembar_verifikasi_pose_14_kondisi.png`) — tinggal dilengkapi kolom silang `penghitung_a` (Arya) & `penghitung_b` (Monica).

### 9. Bagaimana memeriksa hasilnya?
Jalankan `python -m src.protokol.mutu` (`LULUS=True`) dan `python -m pytest -q` (`22 passed`). Verifikasi `git diff main -- src/common/ data/MANIFEST.json` kosong dan seluruh `results/*/metrics.json` menunjukkan `n_test = 0`.

### 10. Bagaimana menyimpan pekerjaan?
Simpan di `src/protokol/`, `tests/`, `data/acuan_hitungan.csv`, `reports/mutu-data.md`, dan lembar verifikasi bebas wajah di `hasil_pekerjaan/`.

### 11. Apa yang harus diunggah ke GitHub?
Daftar lengkap berkas dan perintah Git tersedia pada `FILE_YANG_HARUS_DI_GITHUB.md` di folder ini.

### 12. Apa yang harus ditautkan di komentar Workbench?
Tempel URL PR cabang `123450073/sprint-2`, tautan `src/protokol/PROTOKOL.md`, `reports/mutu-data.md`, dan `data/acuan_hitungan.csv`. *(Gunakan draf siap pakai pada `KOMENTAR_WORKBENCH.md`.)*

### 13. Kapan tugas dianggap selesai?
1) `PROTOKOL.md` memuat protokol Sprint 2 & perubahannya dari Sprint 1. 2) `python -m pytest -q` lolos tanpa kebocoran partisipan. 3) Semua anggota memakai `data_hash` sama (`6ba5043ae5c45b7be5631417843f7733`). 4) Data uji (`--final`, `P07–P08`) belum disentuh (`n_test = 0`).
