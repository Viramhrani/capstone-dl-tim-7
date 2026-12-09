# Template Komentar Workbench — Backlog `#25` (Monica Patricia Tanjung)

**Halaman Workbench:** https://sd.itera.ac.id/workbench/capstone/tim/tim_61f8f0b37084  
**Kartu:** `#25` — Koreksi protokol Sprint 1 dipakai semua jalur: src/protokol dan PROTOKOL.md  
**Aturan Alur Status (`B3 Proses`):** Pastikan kartu melewati **`Backlog` → `Dikerjakan` → `Review`**. Jangan memindahkan kartu ke `Review` sebelum Pull Request benar-benar tersedia di GitHub, dan jangan menandai `Selesai` sendiri sebelum persetujuan pembimbing.

---

## A. Komentar Awal *(kirim saat memindahkan kartu ke `Dikerjakan`)*
> Mulai mengerjakan #25 (Penjaga Data — tenggat 6 Des): menambahkan sakelar A0/A1 di src/protokol/data.py, skrip uji geser independen src/protokol/mutu.py, pengujian pytest anti-kebocoran, pembaruan PROTOKOL.md Sprint 2, dan acuan hitungan 14 kondisi validasi P05-P06 tanpa menyentuh holdout P07-P08.

---

## B. Komentar Progres *(kirim setelah verifikasi lokal / sebelum push PR)*
> Protokol Sprint 2 (#25) terverifikasi lokal: python -m src.protokol.mutu LULUS (korelasi fisik label-elevasi naik -0,0086 di A0 -> +0,7993 di A1, Cohen's d = 1,8767), python -m pytest -q 22/22 PASS, data_hash tetap seragam 6ba5043ae5c45b7be5631417843f7733, holdout P07-P08 tersegel ketat (n_test=0, ditolak otomatis pada LOPO & hitung repetisi), dan data/acuan_hitungan.csv (14 kondisi val) siap dikonfirmasi silang bersama Arya (penghitung_a/penghitung_b).

---

## C. Komentar Akhir / Pengajuan Review *(kirim SETELAH PR dibuka di GitHub & ganti placeholder URL PR)*
> Pekerjaan #25 selesai: PROTOKOL.md memuat protokol Sprint 2 & perubahan dari Sprint 1, python -m pytest -q 22/22 PASS, uji geser mutu.py LULUS, semua jalur memakai data_hash seragam 6ba5043ae5c45b7be5631417843f7733, dan holdout belum disentuh (n_test=0). PR: [TEMPEL_URL_PR_123450073_SETELAH_PUSH]. Mohon review.
