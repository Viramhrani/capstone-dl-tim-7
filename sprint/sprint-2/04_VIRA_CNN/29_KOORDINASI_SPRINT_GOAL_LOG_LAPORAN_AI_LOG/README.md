# Panduan Lengkap Backlog `#29` — Sprint Goal Sprint 2, Log Sprint, laporan reports/tim.md, dan AI_LOG.md

- **Penanggung Jawab:** Vira Putri Maharani (`122450129`) — *Koordinator Tim*
- **Tenggat Workbench:** `9 Desember 2026` · **Bobot:** `2` poin
- **Cabang Git Disarankan:** `122450129/sprint-2`
- **Aturan Wajib Sprint 2:** Data uji holdout `P07–P08` **DILARANG** disentuh (`n_test = 0`, jangan jalankan `--final`), `data_hash = 6ba5043ae5c45b7be5631417843f7733`, dan dilarang menampilkan foto wajah partisipan.

---

### 1. Apa maksud tugas ini?
Menuliskan Sprint Goal Sprint 2 di Papan Tim Workbench, memastikan 4/4 anggota mengisi Log Sprint 2 sebelum `10 Des 2026 23.59 WIB`, menyusun laporan komparasi tim `reports/tim.md` lengkap (6 bagian resmi pembimbing: Ringkasan, Protokol, Hasil, Analisis, Rekomendasi, Pembagian kerja), dan memperbarui `AI_LOG.md` dengan baris jujur seluruh 4 anggota.

### 2. Mengapa tugas ini harus dilakukan?
Menentukan nilai tim `B4 (25%)`, faktor kontribusi (`AI_LOG.md` wajib ada untuk semua anggota), dan kelengkapan lampu hijau `4/4` di Sprint 2.

### 3. Apa yang harus disiapkan?
Seluruh angka hasil dari `results/`, `reports/hasil_komparasi.md`, `reports/hasil_ablasi_sprint2.md`, `reports/hasil_hitung_repetisi.md`, dan `purwarupa/ringkasan_bmin.json` tersedia.

### 4. File apa yang harus dibuka?
`reports/tim.md`, `AI_LOG.md`, `sprint/sprint-2/README_SPRINT_2.md`, `STATUS_BACKLOG_SPRINT_2.md`, dan `LOG_SPRINT_2.md`.

### 5. Bagaimana langkah pengerjaannya?
Lihat panduan langkah demi langkah terperinci pada `LANGKAH_PENGERJAAN.md` di folder ini.

### 6. Tools atau aplikasi apa yang digunakan?
Markdown editor, Workbench ITERA (`Papan Tim` & `Log Sprint`), Git/GitHub.

### 7. Kode Python apa yang harus dijalankan?
```bash
# Verifikasi konsistensi angka & batas kata laporan individu (<= 1.200 kata):
python -c "from pathlib import Path; [print(p.name, len(p.read_text('utf-8').split()), 'kata') for p in sorted(Path('reports/individu').glob('12*.md'))]"
```

### 8. Apa hasil yang harus diperoleh?
- **Sprint Goal Sprint 2:** Disiapkan & diisi di Papan Tim Workbench sesuai status **L2**.
- **`reports/tim.md`:** Lengkap 6 bagian resmi pembimbing dengan angka 3-seed `mean ± std`, tabel ablation tiap jalur (termasuk `A0/A1` & `P0/P1`), LOPO-CV, tabel 14 kondisi hitung repetisi, alasan Purwarupa B-min, dan batas berlaku data — memisahkan fakta dan interpretasi/dugaan.
- **`AI_LOG.md`:** Memuat baris Sprint 2 jujur dari seluruh **4/4 anggota (`122450129`, `123450063`, `123450070`, `123450073`)** dengan kolom `Apa yang diubah & diverifikasi dari keluarannya` terisi lengkap.
- **`LOG_SPRINT_2.md`:** Catatan lokal lengkap + teks siap tempel `≤ 600` karakter untuk seluruh 4 anggota; Log Vira disinkronkan di Workbench, sementara Arya/Salsabila/Monica perlu mengirim lewat login masing-masing sebelum `10 Des 23.59 WIB`.

### 9. Bagaimana memeriksa hasilnya?
Periksa 6 bagian `reports/tim.md`, cek 4 NIM hadir di `AI_LOG.md`, cek Sprint Goal muncul di banner Sprint 2 Workbench, dan pantau tab `Log Sprint` sampai indikator `4/4` hijau.

### 10. Bagaimana menyimpan pekerjaan?
Simpan `reports/tim.md`, `AI_LOG.md`, dan folder lengkap `sprint/sprint-2/` di repositori tim.

### 11. Apa yang harus diunggah ke GitHub?
Daftar lengkap berkas dan perintah Git tersedia pada `FILE_YANG_HARUS_DI_GITHUB.md` di folder ini.

### 12. Apa yang harus ditautkan di komentar Workbench?
Tempel URL PR cabang `122450129/sprint-2`, tautan `reports/tim.md`, dan `AI_LOG.md` di kartu `#29`. *(Gunakan draf siap pakai pada `KOMENTAR_WORKBENCH.md`.)*

### 13. Kapan tugas dianggap selesai?
1) Sprint Goal Sprint 2 terisi di Workbench. 2) Log Sprint 4/4 anggota terisi sebelum `10 Des 23.59 WIB`. 3) `reports/tim.md` Sprint 2 lengkap 6 bagian. 4) `AI_LOG.md` memuat baris jujur semua 4 anggota. 5) Jejak DoD A & B-min terlihat di Papan Tim.
