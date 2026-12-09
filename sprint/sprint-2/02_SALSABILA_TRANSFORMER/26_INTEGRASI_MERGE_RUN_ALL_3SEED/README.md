# Panduan Lengkap Backlog `#26` — Merge semua jalur dan python run_all.py --seeds 1 2 3 menghasilkan tabel komparasi

- **Penanggung Jawab:** Salsabila Putri Maharani (Kolab: Vira) (`123450070`) — *Integrator (belum ditetapkan di Workbench -> tetapkan ke Salsabila)*
- **Tenggat Workbench:** `8 Desember 2026` · **Bobot:** `3` poin
- **Cabang Git Disarankan:** `123450070/sprint-2 (lalu merge ke main)`
- **Aturan Wajib Sprint 2:** Data uji holdout `P07–P08` **DILARANG** disentuh (`n_test = 0`, jangan jalankan `--final`), `data_hash = 6ba5043ae5c45b7be5631417843f7733`, dan dilarang menampilkan foto wajah partisipan.

---

### 1. Apa maksud tugas ini?
Mengintegrasikan seluruh cabang anggota (`#20`–`#25`, `#27`) melalui Pull Request yang di-review ke `main`, lalu menjalankan `python run_all.py --seeds 1 2 3` dan `python -m src.protokol.analisis` untuk membentuk tabel komparasi `reports/hasil_komparasi.md` (`mean ± std`) dan memastikan seluruh `results/*/metrics.json` memiliki `data_hash` seragam (`n_test = 0`).

### 2. Mengapa tugas ini harus dilakukan?
Menjadi syarat inti reproduksibilitas tim (`B5`) dan bahan numerik tunggal bagi `reports/tim.md` serta `README.md` Portofolio.

### 3. Apa yang harus disiapkan?
Seluruh PR `#20`–`#25` siap di-review dan di-merge ke `main`, `run_all.py` dan `src/protokol/analisis.py` mutakhir.

### 4. File apa yang harus dibuka?
`run_all.py`, `src/protokol/analisis.py`, `reports/hasil_komparasi.md`, `reports/analisis_kesalahan.md`, dan seluruh `results/*/metrics.json`.

### 5. Bagaimana langkah pengerjaannya?
Lihat panduan langkah demi langkah terperinci pada `LANGKAH_PENGERJAAN.md` di folder ini.

### 6. Tools atau aplikasi apa yang digunakan?
Python 3.11, Git/GitHub PR Review, DSWorkbench (`Periksa artefak`).

### 7. Kode Python apa yang harus dijalankan?
```bash
python -m src.protokol.mutu
python -m pytest -q
python run_all.py --seeds 1 2 3
python -m src.protokol.analisis
python -m src.tim.hitung_repetisi --acuan data/acuan_hitungan.csv
```

### 8. Apa hasil yang harus diperoleh?
- `python run_all.py --seeds 1 2 3` berjalan tuntas untuk seluruh 6 jalur (`baseline`, `pembanding_rf`, `122450129`, `123450063`, `123450070`, `123450073`) dengan **`data_hash` KONSISTEN 100%** (`6ba5043ae5c45b7be5631417843f7733`) dan **`n_test = 0`**.
- `reports/hasil_komparasi.md` & `reports/analisis_kesalahan.md` terbentuk otomatis: seluruh 4 model DL + RF meraih **`14/14` voting kondisi** dan **`0` klip tertukar** pada pasangan sulit `pergelangan ↔ angkat lengan` serta `putar leher ↔ putar bahu`.

### 9. Bagaimana memeriksa hasilnya?
Buka `reports/hasil_komparasi.md` dan verifikasi semua 6 baris memiliki `mean ± std`, `data_hash` seragam `KONSISTEN 100%`, dan jalankan *Periksa artefak* di DSWorkbench setelah merge ke `main`.

### 10. Bagaimana menyimpan pekerjaan?
Simpan `run_all.py`, `src/protokol/analisis.py`, `reports/hasil_komparasi.md`, dan `reports/analisis_kesalahan.*` di root/folder `reports/` lalu merge ke `main`.

### 11. Apa yang harus diunggah ke GitHub?
Daftar lengkap berkas dan perintah Git tersedia pada `FILE_YANG_HARUS_DI_GITHUB.md` di folder ini.

### 12. Apa yang harus ditautkan di komentar Workbench?
Tempel daftar URL PR yang sudah di-merge, tautan `reports/hasil_komparasi.md` di `main`, dan screenshot/bukti lolos *Periksa artefak* DSWorkbench. *(Gunakan draf siap pakai pada `KOMENTAR_WORKBENCH.md`.)*

### 13. Kapan tugas dianggap selesai?
1) Seluruh PR Sprint 2 anggota ter-merge ke `main` lewat review. 2) `reports/hasil_komparasi.md` memuat 4 jalur DL + non-DL + baseline (`mean ± std`). 3) Semua `metrics.json` lolos *Periksa artefak* dengan `data_hash` sama (`n_test = 0`).
