# Panduan Push & Workbench Sprint 2 — MONICA (NIM: `123450073`)

Hai Monica! Ini paket lengkap tugas **Sprint 2** bagianmu (**PRIORITAS PERTAMA** karena `#25` tenggat **6 Desember 2026**):
- **Jalur Model:** Autoencoder (`TemporalAEKlasifikasi` — GroupNorm + clamp, `11.932` param teringan, 3-seed F1 **`0,9786 ± 0,0047`**, LOPO `0,9705`)
- **Peran Sampingan:** Penjaga Data & Evaluasi (`#25` Protokol L2 + `#23` AE)
- **Aturan penting:** Holdout `P07–P08` **TETAP TERSEGEL** (`n_test = 0`, jangan pernah jalankan `--final` di Sprint 2).

---

## A. Langkah Push & Buka PR di GitHub (5 Menit)

1. Buka terminal di folder repo `capstone-dl-tim-7` di laptopmu (atau clone dulu bila belum ada):
   ```bash
   git clone https://github.com/Viramhrani/capstone-dl-tim-7.git
   cd capstone-dl-tim-7
   ```
2. Ambil `main` terbaru dan buat cabang Sprint 2 milikmu:
   ```bash
   git fetch origin
   git checkout -B 123450073/sprint-2 origin/main
   ```
3. **Salin SEMUA folder & file** dari paket ini (`.gitignore`, `data/`, `src/`, `tests/`, `models/`, `results/`, `reports/`, `sprint/`) langsung ke **root folder `capstone-dl-tim-7`** (pilih **Replace / Timpa** bila diminta).
   *(Jangan salin `PANDUAN_PUSH.md` ke repo!)*
4. *(Opsional tapi sangat disarankan untuk `#25`)* Cek silang 14 kurva di `sprint/sprint-2/03_MONICA_AE/25_KOREKSI_PROTOKOL_DAN_ACUAN_HITUNGAN/hasil_pekerjaan/lembar_verifikasi_pose_14_kondisi.png` bersama Arya, lalu isi kolom `penghitung_b` di `data/acuan_hitungan.csv`.
5. Cek tidak ada file besar/wajah ikut masuk, lalu commit & push:
   ```bash
   git status
   git add .gitignore data/acuan_hitungan.csv src/protokol/data.py src/protokol/mutu.py src/protokol/PROTOKOL.md src/protokol/jalankan_ablasi_sprint2.py tests/test_protokol_sprint2.py models/123450073/ results/123450073/ reports/mutu-data.md reports/pemeriksaan_data.md reports/individu/123450073.md sprint/sprint-2/03_MONICA_AE/
   git commit -m "feat(123450073): protokol L2 Sprint 2, pytest, acuan hitungan, & AE GroupNorm 3 seed (#25, #23)"
   git push -u origin 123450073/sprint-2
   ```
6. Buka https://github.com/Viramhrani/capstone-dl-tim-7/pulls → klik **Compare & pull request** dari `123450073/sprint-2` ke `main` → buat PR → **salin URL PR-nya**!
7. **WAJIB untuk nilai `B3`:** Buka **1 PR rekan** (mis. Vira / Arya / Salsabila), periksa, dan berikan review/approve!

---

## B. Langkah di Workbench ITERA (Login Akun Monica!)

Buka: https://sd.itera.ac.id/workbench/capstone/tim/tim_61f8f0b37084

1. **Pindahkan kartu `#25` dan `#23` secara bertahap:** `Backlog` → **`Dikerjakan`** dulu (jangan lompat langsung ke `Review`!).
2. Setelah PR GitHub jadi, **tempel URL PR** di kolom *Tautan* kartu `#25` dan `#23`, kirim komentar akhir di bawah ini, lalu pindahkan ke **`Review`**:
   - **Komentar `#25`:**
     > Pekerjaan #25 selesai: src/protokol/data.py kini mendukung sakelar A0/A1 & LOPO non-uji, python -m src.protokol.mutu LULUS (korelasi fisik label-elevasi naik -0,0086 -> +0,7993), python -m pytest -q 22/22 PASS, PROTOKOL.md memuat perubahan Sprint 2, data/acuan_hitungan.csv (14 kondisi val) tersedia, semua jalur memakai data_hash seragam 6ba5043ae5c45b7be5631417843f7733, dan holdout P07-P08 belum disentuh (n_test=0). PR: [TEMPEL_URL_PR_MU]. Mohon review.
   - **Komentar `#23`:**
     > Pekerjaan #23 selesai: TemporalAE GroupNorm(4) + w=0,15 + clamp(+-10) menyembuhkan Kondisi #47 (voting 14/14; val_recon_mse turun 15,6x dari 12,56 ke 0,81; hanya 11.932 param & 2,29 ms). Hasil 3 seed: val_macro_f1 = 0,9786 +- 0,0047, LOPO-CV 6 non-uji = 0,9705 +- 0,0396, 4 kelompok ablation (A0/A1, BN vs GN, bobot 0/0,15/0,30, latent 8/12/24) tercatat di models/123450073/catatan.md. data_hash = 6ba5043ae5c45b7be5631417843f7733, n_test = 0. PR: [TEMPEL_URL_PR_MU]. Mohon review.

---

## C. Isi Log Sprint 2 di Workbench (Tutup: `10 Des 2026, 23.59 WIB`)

Buka tab **Log Sprint** → klik tombol **`log`** pada baris **Monica** kolom **Sprint 2** → tempel 3 kotak ini lalu klik **`Kirim log`**:

- **Selesai:**
  `Tuntas #25 & #23 (n_test=0, hash 6ba5043ae5c45b7be5631417843f7733). #25 Protokol L2: tambah sakelar A0/A1 & LOPO non-uji di src/protokol/data.py, uji geser mutu.py LULUS (korelasi -0.0086->+0.7993), 22/22 pytest PASS, PROTOKOL.md Sprint 2 & data/acuan_hitungan.csv (14 val). #23 AE: ganti BatchNorm->GroupNorm(4)+w=0.15+clamp(+-10) sembuhkan #47 (MSE 12.56->0.81), 3-seed F1 0.9786+-0.0047, LOPO 0.9705, teringan 11.932 param (2.29 ms), PR ke main dibuka.`
- **Berikutnya:**
  `Review PR rekan, selesaikan konfirmasi silang manual kolom penghitung_b di data/acuan_hitungan.csv bersama Arya, pastikan Periksa artefak DSWorkbench cocok HEAD setelah merge, dan siapkan Uji Purwarupa 9 Des & Wawancara Tim B1.`
- **Hambatan:**
  `Konfirmasi manual silang 2 penghitung di data/acuan_hitungan.csv masih dikoordinasikan bersama Arya; holdout P07-P08 tetap disegel ketat hingga pengumpulan akhir.`
