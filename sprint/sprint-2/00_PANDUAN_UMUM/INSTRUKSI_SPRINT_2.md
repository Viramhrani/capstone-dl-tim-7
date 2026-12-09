# Instruksi Resmi Sprint 2 — Tim 7 (`Ruang Gerak` · Ruang Cerdas 5 Volt)

**Sumber Resmi:** Workbench ITERA (`https://sd.itera.ac.id/workbench/capstone/tim/tim_61f8f0b37084`), Halaman Capstone & Aturan (`https://sd.itera.ac.id/workbench/capstone/aturan`), serta seluruh 10 kartu backlog Sprint 2 (`#20`–`#29`) yang diterbitkan oleh Pak Ardika Satria (`2 Des 2026, 17.52 WIB`).

---

## 1. Jadwal & Batas Waktu Resmi Sprint 2

| Kegiatan | Tanggal / Batas Waktu (WIB) | Keterangan |
|---|---|---|
| Periode Sprint 2 | **7 Des 2026 – 9 Des 2026** *(dimulai lebih awal)* | Seluruh 10 kartu `#20`–`#29` (`41` poin) |
| Tenggat `#25` (Penjaga Data — Protokol) | **6 Des 2026** | Prioritas paling awal (dependensi semua jalur) |
| Tenggat `#20`–`#24` (4 Jalur DL + Non-DL) | **7 Des 2026** | Penyempurnaan + ≥2 ablation + 3 seed |
| Tenggat `#26` & `#27` (Merge `run_all` & Purwarupa B-min) | **8 Des 2026** | Integrasi 3 seed & ekspor purwarupa B-min |
| Tenggat `#28` & `#29` (Draf Portofolio & Laporan/AI Log) | **9 Des 2026** | Klon bersih, draf Portofolio, `reports/tim.md`, `AI_LOG.md` |
| Penutupan Log Sprint 2 & Bukti | **10 Des 2026, 23.59 WIB** | 24 jam setelah Sprint 2 berakhir (tidak bisa susulan) |
| Uji Purwarupa Meja 5 Volt *(di kartu Kasus tim)* | **Rab 9 Des 2026, 09.30–10.00 WIB** | Sesuaikan konfirmasi dengan Pak Ardika |
| Pilihan Favorit Galeri | **6 Des – 12 Des 2026** | Melalui profil Galeri Workbench |
| Wawancara Tim (B1) | **13 Des – 19 Des 2026** | 10 mnt/anggota + 10 mnt tim (rekam layar & suara) |

---

## 2. Status Data Tim (`L2`) dan Perbedaan Utama dari Sprint 1

1. **Status tim: `L2`** — data menjawab pertanyaan kasus **setelah koreksi protokol** (geser label `~+28 s`, jendela bersih `28,0–46,0 s`, dan pembuangan 8 kondisi ekor blok).
2. **Data Sprint 1 dipakai apa adanya:** TIDAK ada pengambilan data ulang.
3. **Data uji holdout DILARANG disentuh di Sprint 2:** Jangan menjalankan `--final` selama Sprint 2 (`n_test = 0` wajib di seluruh `results/*/metrics.json`). Untuk protokol beku Tim 7 sejak Sprint 1, holdout adalah **`P07–P08`** (`112` klip / `14` kondisi) dan validasi **`P05–P06`** (`112` klip / `14` kondisi).
4. **Demo Sprint 2 TIDAK WAJIB:** Baik banner Sprint 2, tab Log Sprint, Panduan, maupun kartu `#28`–`#29` menegaskan **Sprint 2 tanpa demo wajib**. Penggantinya adalah **Purwarupa B-min (`#27`)** dan **repo rapi sebagai draf di `https://sd.itera.ac.id/portofolio/` (`#28`)** yang terbukti dapat dijalankan ulang dari klon bersih.
5. **Kedalaman eksperimen (DoD A):**
   - Penyempurnaan komponen dari temuan Sprint 1 (mis. perbaikan `BatchNorm1d → GroupNorm` + *z-score clamp* untuk anomali Kondisi `#47` pada CNN & AE).
   - Minimal **2 ablation** per jalur DL (1 seed cukup untuk ablation; **salah satu ablation wajib adalah sebelum vs sesudah koreksi 28–46 s**, plus ablation utama *piksel vs titik pose*, arsitektur, fitur sudut, LOPO-CV, atau hitung repetisi `R0 vs R1`).
   - **3 seed (`1, 2, 3`)** pada konfigurasi akhir seluruh jalur (termasuk baseline & non-DL), dilaporkan sebagai **`rerata ± simpangan baku`** (`mean ± std`).
6. **Hitung repetisi (`data/acuan_hitungan.csv`):**
   - Wajib menyiapkan acuan hitungan pada 8–16 kondisi validasi (Tim 7 menyiapkan seluruh `14` kondisi validasi `P05–P06` pada `data/acuan_hitungan.csv`) dengan kolom verifikasi 2 penghitung manusia.
   - **DILARANG** memakai angka instruksi `"lakukan 10 kali"` sebagai *ground truth*!
7. **Privasi mutlak:** Dilarang menampilkan foto/video wajah partisipan pada repo, README, laporan, maupun sampul Portofolio. Seluruh pemodelan memakai koordinat & sudut 33 titik pose MediaPipe (`data/pose_sesi_16nov.npz`).

---

## 3. Kebijakan Penilaian Berlaku (Efektif 29 November 2026)

- **`B1` (30%, Individu):** Komponen milik sendiri (dikalikan pengali wawancara `×1,0` / `×0,7` / `×0,3`).
- **`B2` (15%, Individu):** Laporan perorangan `reports/individu/<nim>.md` (maksimal `1.200` kata).
- **`B3` (15%, Individu):** `50% lampu Papan Tim + 50% mutu kartu sprint milikmu` (kartu lengkap ≥12 kata deskripsi, kriteria selesai, poin, **tautan bukti**; alur wajib melewati **`Dikerjakan → Review`** sebelum disetujui pembimbing; Log Sprint harus mengisi ketiga kotak `Selesai`, `Berikutnya`, `Hambatan` dan **menyebut nomor kartu** seperti `#20` / `T-20`).
- **`B4` (25%, Tim):** Analisis integrasi/komparasi di `reports/tim.md` (6 bagian wajib dari pembimbing).
- **`B5` (15%, Tim):** Reproduksibilitas satu perintah dari nol (`python run_all.py --seeds 1 2 3`) + `README.md` + `requirements.txt` terkunci.
- **`Faktor kontribusi = 0,8 + 0,2 × rerata(lampu, kebenaran kartu, AI Log)`:** **`AI_LOG.md` WAJIB ada** di repo tim dan memuat baris jujur dari **semua 4 anggota** dengan kolom **`Apa yang diubah dari keluarannya`** terisi. Jika `AI_LOG.md` tidak ada, komponen ini bernilai **0 untuk seluruh tim**.

---

## 4. Daftar Lengkap 10 Backlog Resmi Sprint 2 (`41` Poin)

| No. | Judul Backlog (Verbatim Workbench) | Penanggung Jawab Workbench | Poin | Prioritas | Tenggat |
|---:|---|---|---:|---|---|
| `#20` | `[CNN] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir` | Vira Putri Maharani (`122450129`) | 5 | Mendesak | 7 Des |
| `#21` | `[RNN] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir` | Arya Muda Siregar (`123450063`) | 5 | Mendesak | 7 Des |
| `#22` | `[Transformer] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir` | Salsabila Putri Maharani (`123450070`) | 5 | Mendesak | 7 Des |
| `#23` | `[AE] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir` | Monica Patricia Tanjung (`123450073`) | 5 | Mendesak | 7 Des |
| `#24` | `Pembanding non-DL: ablation dan tiga seed pada protokol Sprint 2` | Salsabila Putri Maharani (`123450070`) | 3 | Mendesak | 7 Des |
| `#25` | `Koreksi protokol Sprint 1 dipakai semua jalur: src/protokol dan PROTOKOL.md` | Monica Patricia Tanjung (`123450073`) | 3 | Mendesak | **6 Des** |
| `#26` | `Merge semua jalur dan python run_all.py --seeds 1 2 3 menghasilkan tabel komparasi` | *(Kosong di Workbench → Integrator: Salsabila `123450070`, kolab Vira)* | 3 | Mendesak | 8 Des |
| `#27` | `Purwarupa B-min: jalur terpilih diekspor, ukuran dan latensi dicatat, 3–5 contoh inferensi` | Arya Muda Siregar (`123450063`) | 5 | Mendesak | 8 Des |
| `#28` | `Rapikan repo tim menjadi draf Portofolio di sd.itera.ac.id/portofolio yang bisa dijalankan ulang` | *(Kosong di Workbench → Integrator: Salsabila `123450070`, kolab Vira)* | 5 | Mendesak | 9 Des |
| `#29` | `Sprint Goal Sprint 2, Log Sprint, laporan reports/tim.md, dan AI_LOG.md` | Vira Putri Maharani (`122450129`) | 2 | Tinggi | 9 Des |
