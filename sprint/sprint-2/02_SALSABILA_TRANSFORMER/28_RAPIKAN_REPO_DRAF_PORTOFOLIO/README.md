# Panduan Lengkap Backlog `#28` — Rapikan repo tim menjadi draf Portofolio di sd.itera.ac.id/portofolio yang bisa dijalankan ulang

- **Penanggung Jawab:** Salsabila Putri Maharani (Kolab: Vira) (`123450070`) — *Integrator & Portofolio (belum ditetapkan di Workbench -> tetapkan ke Salsabila)*
- **Tenggat Workbench:** `9 Desember 2026` · **Bobot:** `5` poin
- **Cabang Git Disarankan:** `123450070/sprint-2 (lalu main)`
- **Aturan Wajib Sprint 2:** Data uji holdout `P07–P08` **DILARANG** disentuh (`n_test = 0`, jangan jalankan `--final`), `data_hash = 6ba5043ae5c45b7be5631417843f7733`, dan dilarang menampilkan foto wajah partisipan.

---

### 1. Apa maksud tugas ini?
Merapikan isi repositori (tanpa cache/data besar/wajah), menjadikan `README.md` halaman depan Portofolio yang lengkap (`Cara menjalankan ulang`, 3-seed, B-min, 5 contoh, batas data, tautan `reports/tim.md` & `AI_LOG.md`), menguji eksekusi dari **klon bersih** di folder baru, dan mengimpor repo publik sebagai **draf** di `https://sd.itera.ac.id/portofolio/`.

### 2. Mengapa tugas ini harus dilakukan?
Sprint 2 tidak wajib video demo; sebagai gantinya, draf Portofolio yang bersih dan terbukti berjalan dari klon bersih menjadi bukti utama reproduksibilitas (`B5`) dan publikasi karya tim.

### 3. Apa yang harus disiapkan?
Seluruh PR Sprint 2 (`#20`–`#27`, `#29`) sudah di-merge ke `main`, repo GitHub berstatus publik, dan akun GitHub ditautkan ke `https://sd.itera.ac.id/portofolio/`.

### 4. File apa yang harus dibuka?
`README.md`, `.gitignore`, `requirements.txt`, `reports/grafik_sprint2_ringkasan.png`, dan `hasil_pekerjaan/log_klon_bersih.txt`.

### 5. Bagaimana langkah pengerjaannya?
Lihat panduan langkah demi langkah terperinci pada `LANGKAH_PENGERJAAN.md` di folder ini.

### 6. Tools atau aplikasi apa yang digunakan?
Git, Python `venv`, `pytest`, `run_all.py`, browser (`https://sd.itera.ac.id/portofolio/`).

### 7. Kode Python apa yang harus dijalankan?
```bash
# Uji klon bersih di folder terpisah (bukan folder kerja utama):
git clone <url-atau-repo-lokal> C:\Temp\uji-klon-tim7
cd C:\Temp\uji-klon-tim7
# Salin 2 berkas MANIFEST (data/label_sesi_16nov.csv & data/pose_sesi_16nov.npz)
python -m src.protokol.mutu
python -m pytest -q
python run_all.py --seeds 1 2 3
python -m src.tim.hitung_repetisi --acuan data/acuan_hitungan.csv
python purwarupa/inferensi.py --kondisi 3 6 43 45 47
```

### 8. Apa hasil yang harus diperoleh?
- `README.md` telah diperbarui memenuhi seluruh elemen *Ikhtisar* Portofolio (kasus, protokol L2, tabel 3-seed & LOPO-CV, Purwarupa B-min `184,19 KB` / `0,606 ms`, 5 contoh validasi, batas data, anggota, tautan `reports/tim.md` & `AI_LOG.md`, serta `Cara menjalankan ulang`).
- `.gitignore` dan `requirements.txt` terkunci (`==`) sudah bersih; gambar sampul bebas wajah siap di `reports/grafik_sprint2_ringkasan.png`.
- Uji klon bersih dilakukan pada folder terpisah dan log lengkapnya dicatat di `hasil_pekerjaan/log_klon_bersih.txt`.
- **Tindakan manual pengguna yang tersisa:** Impor repo dari GitHub ke `https://sd.itera.ac.id/portofolio/` (memerlukan login & otorisasi OAuth GitHub setelah seluruh PR di-merge ke `main`), unggah `reports/grafik_sprint2_ringkasan.png` sebagai sampul (bebas wajah), biarkan berstatus **draf**, lalu tempel tautannya di komentar kartu `#28`.

### 9. Bagaimana memeriksa hasilnya?
Periksa `hasil_pekerjaan/log_klon_bersih.txt` (semua perintah exit code 0, `data_hash` identik `6ba5043ae5c45b7be5631417843f7733`) dan pastikan tampilan `README.md` di GitHub & draf Portofolio rapi tanpa tautan rusak atau wajah partisipan.

### 10. Bagaimana menyimpan pekerjaan?
Simpan `README.md`, `requirements.txt`, `.gitignore`, dan `reports/grafik_sprint2_ringkasan.png` di repo utama; simpan log klon bersih di `hasil_pekerjaan/log_klon_bersih.txt`.

### 11. Apa yang harus diunggah ke GitHub?
Daftar lengkap berkas dan perintah Git tersedia pada `FILE_YANG_HARUS_DI_GITHUB.md` di folder ini.

### 12. Apa yang harus ditautkan di komentar Workbench?
Tempel log uji klon bersih (mesin, tanggal, lama jalan, `data_hash`) **dan** URL draf Portofolio dari `https://sd.itera.ac.id/portofolio/` di komentar kartu `#28`. *(Gunakan draf siap pakai pada `KOMENTAR_WORKBENCH.md`.)*

### 13. Kapan tugas dianggap selesai?
1) `README.md` memuat `Cara menjalankan ulang`. 2) Klon bersih sukses menjalankan `python run_all.py --seeds 1 2 3` (mesin, tanggal, durasi, `data_hash` ditulis di komentar `#28`). 3) Draf Portofolio terbentuk (berstatus draf) dan tautannya ditempel di komentar `#28`.
