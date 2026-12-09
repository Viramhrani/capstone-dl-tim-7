# Langkah Pengerjaan Teknis — Backlog `#24` (Salsabila Putri Maharani)

## Langkah 1 — Persiapan Lingkungan & Cabang Git
1. Pastikan berada di root repositori `C:\Users\asus\workbench-workspace\capstone-dl-tim-7`.
2. Pastikan berkas data primer (`data/label_sesi_16nov.csv` dan `data/pose_sesi_16nov.npz`) ada di folder `data/` tanpa mengubah isinya.
3. Login ke Workbench ITERA menggunakan akun pribadi (`123450070`), buka kartu **`#24`**, dan pindahkan status dari **`Backlog` → `Dikerjakan`** *(wajib untuk nilai alur `B3 proses`)*, lalu kirim **Komentar Awal** dari `KOMENTAR_WORKBENCH.md`.

## Langkah 2 — Menjalankan Kode & Verifikasi Lokal
Jalankan perintah berikut dari root repositori:
```bash
python -m src.pembanding.fitur_sendi_rf --seed 1
python -m src.pembanding.fitur_sendi_rf --seed 2
python -m src.pembanding.fitur_sendi_rf --seed 3
python -m src.tim.hitung_repetisi --acuan data/acuan_hitungan.csv
```

## Langkah 3 — Memeriksa Output yang Diharapkan
Cocokkan hasil terminal dan berkas luaran terhadap hasil terverifikasi berikut:
- **Non-DL RF 3 Seed (`180` stat biomekanik):** Seed 1 `0,9726`, Seed 2 `1,0000`, Seed 3 `0,9922` → **`0,9883 ± 0,0115`** (`14/14`, `103,33 ms/klip`), tetapi **LOPO-CV 6 non-uji `0,9639 ± 0,0494`** (di bawah CNN `0,9748`, TRF `0,9722`, AE `0,9705`).
- **Baseline Starter MLP 3 Seed:** **`0,8651 ± 0,0145`**.
- **Ablation Non-DL (`seed=1`):** `A0 (0,1396) → A1 (0,9726)`; `P0 (0,6863) → P1 (0,9726)`; `cw=balanced (0,9831)`; `24 koord (0,9896)`; `12 sudut (0,9545)`; `RBF-SVM` ringan `4,38–4,57 ms` (`0,8554–0,9223`, LOPO `0,9270`).
- **Hitung Repetisi (`R0` vs `R1`, 14 kondisi val):** MAE turun dari `5,643` (naif 10) & `4,214` (`R0`) → **`1,143` (`R1`, `-72,9%`)**.

Pengecekan wajib:
- Cek `results/pembanding_rf/seeds_summary.json`, `results/baseline/seeds_summary.json`, `src/pembanding/catatan_non_dl.md`, dan `reports/hasil_hitung_repetisi.md`; pastikan angka non-DL tampil di `reports/hasil_komparasi.md`.
- Jalankan `python -m pytest -q` dan pastikan seluruh **22/22** pengujian lulus.

## Langkah 4 — Commit, Push, Pull Request, & Review Rekan
1. Periksa berkas yang akan di-commit memakai `git status` (pastikan tidak ada `.jpg`, `.npz`, `.pt`, atau `__pycache__`).
2. Jalankan perintah Git pada `FILE_YANG_HARUS_DI_GITHUB.md` untuk push ke cabang `123450070/sprint-2`.
3. Buka **Pull Request** ke `main` di `https://github.com/Viramhrani/capstone-dl-tim-7/pulls` dan minta minimal 1 rekan melakukan review (serta lakukan review untuk 1 PR rekan!).

## Langkah 5 — Pembaruan Workbench & Log Sprint 2
1. Tempel URL Pull Request pada kolom **Tautan** di kartu `#24` Workbench.
2. Kirim **Komentar Akhir / Pengajuan Review** dari `KOMENTAR_WORKBENCH.md` (ganti placeholder URL PR dengan tautan PR asli).
3. Pindahkan kartu `#24` dari **`Dikerjakan` → `Review`**.
4. Kirim **Log Sprint 2** di tab `Log Sprint` Workbench sebelum **`10 Desember 2026, 23.59 WIB`** (salin teks khusus `Salsabila Putri Maharani` dari `sprint/sprint-2/LOG_SPRINT_2.md` yang sudah menyebut nomor kartu `#24`).
