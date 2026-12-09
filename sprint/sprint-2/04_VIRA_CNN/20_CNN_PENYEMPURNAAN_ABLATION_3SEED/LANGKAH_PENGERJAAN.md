# Langkah Pengerjaan Teknis — Backlog `#20` (Vira Putri Maharani)

## Langkah 1 — Persiapan Lingkungan & Cabang Git
1. Pastikan berada di root repositori `C:\Users\asus\workbench-workspace\capstone-dl-tim-7`.
2. Pastikan berkas data primer (`data/label_sesi_16nov.csv` dan `data/pose_sesi_16nov.npz`) ada di folder `data/` tanpa mengubah isinya.
3. Login ke Workbench ITERA menggunakan akun pribadi (`122450129`), buka kartu **`#20`**, dan pindahkan status dari **`Backlog` → `Dikerjakan`** *(wajib untuk nilai alur `B3 proses`)*, lalu kirim **Komentar Awal** dari `KOMENTAR_WORKBENCH.md`.

## Langkah 2 — Menjalankan Kode & Verifikasi Lokal
Jalankan perintah berikut dari root repositori:
```bash
python models/122450129/run.py --seed 1
python models/122450129/run.py --seed 2
python models/122450129/run.py --seed 3
python -m src.protokol.jalankan_ablasi_sprint2
```

## Langkah 3 — Memeriksa Output yang Diharapkan
Cocokkan hasil terminal dan berkas luaran terhadap hasil terverifikasi berikut:
- **3-Seed Final (`GroupNorm(8) + clamp(±10) + multi-dilation (1,2,4)`, `45.636` param):** Seed 1 `0,9725`, Seed 2 `0,9730`, Seed 3 `0,9909` → **`val_macro_f1 = 0,9788 ± 0,0086`** (naik `+0,0429` dari Sprint 1!), voting kondisi **`14/14` (`1,0000`)**, latensi PyTorch `3,35 ms` (ONNX **`0,606 ms`**), `n_test = 0`.
- **LOPO-CV 6 non-uji (`P01–P06`):** **`0,9748 ± 0,0333`** (**peringkat #1 terbaik & variansi terendah di Tim 7!** → terpilih untuk Purwarupa B-min `#27`).
- **Ablation (`seed=1`):** `A0 (0,2149) → A1 (0,9725)` (`+0,7576`); `P0 (0,7927) → P1 (0,9725)` (`+0,1798`); `BatchNorm (0,9359) → GroupNorm (0,9451) → GroupNorm+clamp (0,9725)`; `dilation (1,1,1) = 0,9909`; `12 sudut = 0,9816`.

Pengecekan wajib:
- Cek `results/122450129/metrics.json` & `seeds_summary.json` (`data_hash = 6ba5043ae5c45b7be5631417843f7733`, `n_test = 0`) serta `models/122450129/catatan.md`.
- Jalankan `python -m pytest -q` dan pastikan seluruh **22/22** pengujian lulus.

## Langkah 4 — Commit, Push, Pull Request, & Review Rekan
1. Periksa berkas yang akan di-commit memakai `git status` (pastikan tidak ada `.jpg`, `.npz`, `.pt`, atau `__pycache__`).
2. Jalankan perintah Git pada `FILE_YANG_HARUS_DI_GITHUB.md` untuk push ke cabang `122450129/sprint-2`.
3. Buka **Pull Request** ke `main` di `https://github.com/Viramhrani/capstone-dl-tim-7/pulls` dan minta minimal 1 rekan melakukan review (serta lakukan review untuk 1 PR rekan!).

## Langkah 5 — Pembaruan Workbench & Log Sprint 2
1. Tempel URL Pull Request pada kolom **Tautan** di kartu `#20` Workbench.
2. Kirim **Komentar Akhir / Pengajuan Review** dari `KOMENTAR_WORKBENCH.md` (ganti placeholder URL PR dengan tautan PR asli).
3. Pindahkan kartu `#20` dari **`Dikerjakan` → `Review`**.
4. Kirim **Log Sprint 2** di tab `Log Sprint` Workbench sebelum **`10 Desember 2026, 23.59 WIB`** (salin teks khusus `Vira Putri Maharani` dari `sprint/sprint-2/LOG_SPRINT_2.md` yang sudah menyebut nomor kartu `#20`).
