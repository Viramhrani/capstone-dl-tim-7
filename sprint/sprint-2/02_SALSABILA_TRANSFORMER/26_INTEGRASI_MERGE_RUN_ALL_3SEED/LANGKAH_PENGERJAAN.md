# Langkah Pengerjaan Teknis — Backlog `#26` (Salsabila Putri Maharani (Kolab: Vira))

## Langkah 1 — Persiapan Lingkungan & Cabang Git
1. Pastikan berada di root repositori `C:\Users\asus\workbench-workspace\capstone-dl-tim-7`.
2. Pastikan berkas data primer (`data/label_sesi_16nov.csv` dan `data/pose_sesi_16nov.npz`) ada di folder `data/` tanpa mengubah isinya.
3. Login ke Workbench ITERA menggunakan akun pribadi (`123450070`), buka kartu **`#26`**, dan pindahkan status dari **`Backlog` → `Dikerjakan`** *(wajib untuk nilai alur `B3 proses`)*, lalu kirim **Komentar Awal** dari `KOMENTAR_WORKBENCH.md`.

## Langkah 2 — Menjalankan Kode & Verifikasi Lokal
Jalankan perintah berikut dari root repositori:
```bash
python -m src.protokol.mutu
python -m pytest -q
python run_all.py --seeds 1 2 3
python -m src.protokol.analisis
python -m src.tim.hitung_repetisi --acuan data/acuan_hitungan.csv
```

## Langkah 3 — Memeriksa Output yang Diharapkan
Cocokkan hasil terminal dan berkas luaran terhadap hasil terverifikasi berikut:
- `python run_all.py --seeds 1 2 3` berjalan tuntas untuk seluruh 6 jalur (`baseline`, `pembanding_rf`, `122450129`, `123450063`, `123450070`, `123450073`) dengan **`data_hash` KONSISTEN 100%** (`6ba5043ae5c45b7be5631417843f7733`) dan **`n_test = 0`**.
- `reports/hasil_komparasi.md` & `reports/analisis_kesalahan.md` terbentuk otomatis: seluruh 4 model DL + RF meraih **`14/14` voting kondisi** dan **`0` klip tertukar** pada pasangan sulit `pergelangan ↔ angkat lengan` serta `putar leher ↔ putar bahu`.

Pengecekan wajib:
- Buka `reports/hasil_komparasi.md` dan verifikasi semua 6 baris memiliki `mean ± std`, `data_hash` seragam `KONSISTEN 100%`, dan jalankan *Periksa artefak* di DSWorkbench setelah merge ke `main`.
- Jalankan `python -m pytest -q` dan pastikan seluruh **22/22** pengujian lulus.

## Langkah 4 — Commit, Push, Pull Request, & Review Rekan
1. Periksa berkas yang akan di-commit memakai `git status` (pastikan tidak ada `.jpg`, `.npz`, `.pt`, atau `__pycache__`).
2. Jalankan perintah Git pada `FILE_YANG_HARUS_DI_GITHUB.md` untuk push ke cabang `123450070/sprint-2 (lalu merge ke main)`.
3. Buka **Pull Request** ke `main` di `https://github.com/Viramhrani/capstone-dl-tim-7/pulls` dan minta minimal 1 rekan melakukan review (serta lakukan review untuk 1 PR rekan!).

## Langkah 5 — Pembaruan Workbench & Log Sprint 2
1. Tempel URL Pull Request pada kolom **Tautan** di kartu `#26` Workbench.
2. Kirim **Komentar Akhir / Pengajuan Review** dari `KOMENTAR_WORKBENCH.md` (ganti placeholder URL PR dengan tautan PR asli).
3. Pindahkan kartu `#26` dari **`Dikerjakan` → `Review`**.
4. Kirim **Log Sprint 2** di tab `Log Sprint` Workbench sebelum **`10 Desember 2026, 23.59 WIB`** (salin teks khusus `Salsabila Putri Maharani (Kolab: Vira)` dari `sprint/sprint-2/LOG_SPRINT_2.md` yang sudah menyebut nomor kartu `#26`).
