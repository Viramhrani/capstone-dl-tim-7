# Langkah Pengerjaan Teknis — Backlog `#22` (Salsabila Putri Maharani)

## Langkah 1 — Persiapan Lingkungan & Cabang Git
1. Pastikan berada di root repositori `C:\Users\asus\workbench-workspace\capstone-dl-tim-7`.
2. Pastikan berkas data primer (`data/label_sesi_16nov.csv` dan `data/pose_sesi_16nov.npz`) ada di folder `data/` tanpa mengubah isinya.
3. Login ke Workbench ITERA menggunakan akun pribadi (`123450070`), buka kartu **`#22`**, dan pindahkan status dari **`Backlog` → `Dikerjakan`** *(wajib untuk nilai alur `B3 proses`)*, lalu kirim **Komentar Awal** dari `KOMENTAR_WORKBENCH.md`.

## Langkah 2 — Menjalankan Kode & Verifikasi Lokal
Jalankan perintah berikut dari root repositori:
```bash
python models/123450070/run.py --seed 1
python models/123450070/run.py --seed 2
python models/123450070/run.py --seed 3
python -m src.protokol.jalankan_ablasi_sprint2
```

## Langkah 3 — Memeriksa Output yang Diharapkan
Cocokkan hasil terminal dan berkas luaran terhadap hasil terverifikasi berikut:
- **3-Seed Final (`Patch=5, SinPE, 1 lapis Pre-Norm, clamp(±10)`, `32.692` param):** Seed 1 `0,9819`, Seed 2 `0,9818`, Seed 3 `0,9909` → **`val_macro_f1 = 0,9849 ± 0,0043`** (**#1 DL split tetap!**), voting kondisi **`14/14` (`1,0000`)**, latensi `3,31 ms/klip`, `n_test = 0`.
- **LOPO-CV 6 non-uji:** **`0,9722 ± 0,0427`** (**#2 di tim**).
- **Ablation (`seed=1`):** `A0 (0,2567) → A1 (0,9819)` (`+0,7252`); `P0 (0,8411) → P1 (0,9819)` (`+0,1408`); `NoPE (0,9639)` vs `SinPE (0,9819)` (`+0,0180`); `Patch=1 (1,0000)` / `Patch=5 (0,9819)` / `Patch=10 (0,9819)`; `12 sudut (0,9725)`.

Pengecekan wajib:
- Cocokkan `results/123450070/metrics.json` & `seeds_summary.json` (`data_hash = 6ba5043ae5c45b7be5631417843f7733`, `n_test = 0`) dengan tabel di `models/123450070/catatan.md`.
- Jalankan `python -m pytest -q` dan pastikan seluruh **22/22** pengujian lulus.

## Langkah 4 — Commit, Push, Pull Request, & Review Rekan
1. Periksa berkas yang akan di-commit memakai `git status` (pastikan tidak ada `.jpg`, `.npz`, `.pt`, atau `__pycache__`).
2. Jalankan perintah Git pada `FILE_YANG_HARUS_DI_GITHUB.md` untuk push ke cabang `123450070/sprint-2`.
3. Buka **Pull Request** ke `main` di `https://github.com/Viramhrani/capstone-dl-tim-7/pulls` dan minta minimal 1 rekan melakukan review (serta lakukan review untuk 1 PR rekan!).

## Langkah 5 — Pembaruan Workbench & Log Sprint 2
1. Tempel URL Pull Request pada kolom **Tautan** di kartu `#22` Workbench.
2. Kirim **Komentar Akhir / Pengajuan Review** dari `KOMENTAR_WORKBENCH.md` (ganti placeholder URL PR dengan tautan PR asli).
3. Pindahkan kartu `#22` dari **`Dikerjakan` → `Review`**.
4. Kirim **Log Sprint 2** di tab `Log Sprint` Workbench sebelum **`10 Desember 2026, 23.59 WIB`** (salin teks khusus `Salsabila Putri Maharani` dari `sprint/sprint-2/LOG_SPRINT_2.md` yang sudah menyebut nomor kartu `#22`).
