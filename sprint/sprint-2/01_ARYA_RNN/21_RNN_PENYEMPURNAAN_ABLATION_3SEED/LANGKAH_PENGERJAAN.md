# Langkah Pengerjaan Teknis — Backlog `#21` (Arya Muda Siregar)

## Langkah 1 — Persiapan Lingkungan & Cabang Git
1. Pastikan berada di root repositori `C:\Users\asus\workbench-workspace\capstone-dl-tim-7`.
2. Pastikan berkas data primer (`data/label_sesi_16nov.csv` dan `data/pose_sesi_16nov.npz`) ada di folder `data/` tanpa mengubah isinya.
3. Login ke Workbench ITERA menggunakan akun pribadi (`123450063`), buka kartu **`#21`**, dan pindahkan status dari **`Backlog` → `Dikerjakan`** *(wajib untuk nilai alur `B3 proses`)*, lalu kirim **Komentar Awal** dari `KOMENTAR_WORKBENCH.md`.

## Langkah 2 — Menjalankan Kode & Verifikasi Lokal
Jalankan perintah berikut dari root repositori:
```bash
python models/123450063/run.py --seed 1
python models/123450063/run.py --seed 2
python models/123450063/run.py --seed 3
python -m src.protokol.jalankan_ablasi_sprint2
```

## Langkah 3 — Memeriksa Output yang Diharapkan
Cocokkan hasil terminal dan berkas luaran terhadap hasil terverifikasi berikut:
- **3-Seed Final (`Bi-GRU + LayerNorm + MeanMax + clamp(±10)`, `37.572` param):** Seed 1 `0,9805`, Seed 2 `0,9618`, Seed 3 `0,9819` → **`val_macro_f1 = 0,9747 ± 0,0092`**, `val_acc = 0,9762 ± 0,0084`, voting kondisi **`14/14` (`1,0000`)**, latensi `17,16–21,66 ms/klip`, `n_test = 0`.
- **LOPO-CV 6 non-uji (`P01–P06`):** **`0,9610 ± 0,0365`**.
- **Ablation (`seed=1`):** `A0 (0,2391) → A1 (0,9805)` (`+0,7414`); `P0 piksel (0,8718) → P1 pose (0,9805)` (`+0,1087`); `h_last (0,9472)` vs `MeanMax (0,9805)` (`+0,0333`); `Uni-GRU (0,9909, 18.948 param, 9,93 ms)`; `12 sudut (0,9896)`.

Pengecekan wajib:
- Buka `results/123450063/metrics.json` dan `seeds_summary.json`: pastikan `data_hash == 6ba5043ae5c45b7be5631417843f7733`, `n_test == 0`, dan `models/123450063/catatan.md` memuat tabel ablation lengkap dengan kesimpulan satu kalimat.
- Jalankan `python -m pytest -q` dan pastikan seluruh **22/22** pengujian lulus.

## Langkah 4 — Commit, Push, Pull Request, & Review Rekan
1. Periksa berkas yang akan di-commit memakai `git status` (pastikan tidak ada `.jpg`, `.npz`, `.pt`, atau `__pycache__`).
2. Jalankan perintah Git pada `FILE_YANG_HARUS_DI_GITHUB.md` untuk push ke cabang `123450063/sprint-2`.
3. Buka **Pull Request** ke `main` di `https://github.com/Viramhrani/capstone-dl-tim-7/pulls` dan minta minimal 1 rekan melakukan review (serta lakukan review untuk 1 PR rekan!).

## Langkah 5 — Pembaruan Workbench & Log Sprint 2
1. Tempel URL Pull Request pada kolom **Tautan** di kartu `#21` Workbench.
2. Kirim **Komentar Akhir / Pengajuan Review** dari `KOMENTAR_WORKBENCH.md` (ganti placeholder URL PR dengan tautan PR asli).
3. Pindahkan kartu `#21` dari **`Dikerjakan` → `Review`**.
4. Kirim **Log Sprint 2** di tab `Log Sprint` Workbench sebelum **`10 Desember 2026, 23.59 WIB`** (salin teks khusus `Arya Muda Siregar` dari `sprint/sprint-2/LOG_SPRINT_2.md` yang sudah menyebut nomor kartu `#21`).
