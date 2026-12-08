# Langkah Pengerjaan Teknis — Backlog `#25` (Monica Patricia Tanjung)

## Langkah 1 — Persiapan Lingkungan & Cabang Git
1. Pastikan berada di root repositori `C:\Users\asus\workbench-workspace\capstone-dl-tim-7`.
2. Pastikan berkas data primer (`data/label_sesi_16nov.csv` dan `data/pose_sesi_16nov.npz`) ada di folder `data/` tanpa mengubah isinya.
3. Login ke Workbench ITERA menggunakan akun pribadi (`123450073`), buka kartu **`#25`**, dan pindahkan status dari **`Backlog` → `Dikerjakan`** *(wajib untuk nilai alur `B3 proses`)*, lalu kirim **Komentar Awal** dari `KOMENTAR_WORKBENCH.md`.

## Langkah 2 — Menjalankan Kode & Verifikasi Lokal
Jalankan perintah berikut dari root repositori:
```bash
python -m src.protokol.mutu
python -m pytest -q
python -m src.tim.hitung_repetisi --acuan data/acuan_hitungan.csv
```

## Langkah 3 — Memeriksa Output yang Diharapkan
Cocokkan hasil terminal dan berkas luaran terhadap hasil terverifikasi berikut:
- `src/protokol/data.py`: sakelar `koreksi=True/False` & env `PROTOKOL_TANPA_KOREKSI=1` (`A0 vs A1`) + `muat_lopo_non_uji()` (menolak keras holdout `P07–P08`), **`data_hash` tetap identik `6ba5043ae5c45b7be5631417843f7733`**.
- `python -m src.protokol.mutu`: **LULUS** — uji geser independen membuktikan korelasi fisik label–elevasi pergelangan melonjak dari **`-0,0086`** (`A0`) ke **`+0,7993`** (`Cohen's d = 1,8767`, `A1`), dan mengonfirmasi anomali `#47` (`max |z| = 171,76` vs `4,69`).
- `python -m pytest -q`: **`22/22` PASS** (anti-kebocoran, `A0/A1`, LOPO bebas holdout, repetisi, ONNX).
- `data/acuan_hitungan.csv`: seluruh **`14` kondisi validasi `P05–P06`** tercatat dengan tipe gerak (`siklus_berulang` vs `tahan_isometrik`) dan draf audit kurva pose (`lembar_verifikasi_pose_14_kondisi.png`) — tinggal dilengkapi kolom silang `penghitung_a` (Arya) & `penghitung_b` (Monica).

Pengecekan wajib:
- Jalankan `python -m src.protokol.mutu` (`LULUS=True`) dan `python -m pytest -q` (`22 passed`). Verifikasi `git diff main -- src/common/ data/MANIFEST.json` kosong dan seluruh `results/*/metrics.json` menunjukkan `n_test = 0`.
- Jalankan `python -m pytest -q` dan pastikan seluruh **22/22** pengujian lulus.

## Langkah 4 — Commit, Push, Pull Request, & Review Rekan
1. Periksa berkas yang akan di-commit memakai `git status` (pastikan tidak ada `.jpg`, `.npz`, `.pt`, atau `__pycache__`).
2. Jalankan perintah Git pada `FILE_YANG_HARUS_DI_GITHUB.md` untuk push ke cabang `123450073/sprint-2`.
3. Buka **Pull Request** ke `main` di `https://github.com/Viramhrani/capstone-dl-tim-7/pulls` dan minta minimal 1 rekan melakukan review (serta lakukan review untuk 1 PR rekan!).

## Langkah 5 — Pembaruan Workbench & Log Sprint 2
1. Tempel URL Pull Request pada kolom **Tautan** di kartu `#25` Workbench.
2. Kirim **Komentar Akhir / Pengajuan Review** dari `KOMENTAR_WORKBENCH.md` (ganti placeholder URL PR dengan tautan PR asli).
3. Pindahkan kartu `#25` dari **`Dikerjakan` → `Review`**.
4. Kirim **Log Sprint 2** di tab `Log Sprint` Workbench sebelum **`10 Desember 2026, 23.59 WIB`** (salin teks khusus `Monica Patricia Tanjung` dari `sprint/sprint-2/LOG_SPRINT_2.md` yang sudah menyebut nomor kartu `#25`).
