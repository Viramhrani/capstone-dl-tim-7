# Langkah Pengerjaan Teknis — Backlog `#23` (Monica Patricia Tanjung)

## Langkah 1 — Persiapan Lingkungan & Cabang Git
1. Pastikan berada di root repositori `C:\Users\asus\workbench-workspace\capstone-dl-tim-7`.
2. Pastikan berkas data primer (`data/label_sesi_16nov.csv` dan `data/pose_sesi_16nov.npz`) ada di folder `data/` tanpa mengubah isinya.
3. Login ke Workbench ITERA menggunakan akun pribadi (`123450073`), buka kartu **`#23`**, dan pindahkan status dari **`Backlog` → `Dikerjakan`** *(wajib untuk nilai alur `B3 proses`)*, lalu kirim **Komentar Awal** dari `KOMENTAR_WORKBENCH.md`.

## Langkah 2 — Menjalankan Kode & Verifikasi Lokal
Jalankan perintah berikut dari root repositori:
```bash
python models/123450073/run.py --seed 1
python models/123450073/run.py --seed 2
python models/123450073/run.py --seed 3
python -m src.protokol.jalankan_ablasi_sprint2
```

## Langkah 3 — Memeriksa Output yang Diharapkan
Cocokkan hasil terminal dan berkas luaran terhadap hasil terverifikasi berikut:
- **3-Seed Final (`GroupNorm(4) + latent=12 + w=0,15 + clamp(±10)`, `11.932` param — teringan!):** Seed 1 `0,9819`, Seed 2 `0,9719`, Seed 3 `0,9819` → **`val_macro_f1 = 0,9786 ± 0,0047`**, `val_acc = 0,9792 ± 0,0042`, voting **`14/14` (`1,0000`)**, latensi **`2,29 ms/klip`**, `n_test = 0`.
- **Perbaikan `#47` dramatis:** F1 seed 1 naik **`+0,0569`** (`0,9250 → 0,9819`) dan `val_recon_mse` turun **15,6×** (`12,5607 → 0,8056`).
- **LOPO-CV 6 non-uji:** **`0,9705 ± 0,0396`** (**#3 di tim**, mengalahkan Non-DL RF `0,9639`).
- **Ablation (`seed=1`):** `A0 (0,2688) → A1 (0,9819)`; `w=0,00` (`MSE 1,1065`) vs `w=0,15` (`MSE 0,8056`) vs `w=0,30` (`MSE 0,8009`); `latent=8` (`0,9831`, `10.672` param) vs `latent=24` (`0,9831`, `15.712` param).

Pengecekan wajib:
- Cek `results/123450073/metrics.json`, `seeds_summary.json`, dan `training_log.json`: pastikan `val_recon_mse < 1,0`, `data_hash == 6ba5043ae5c45b7be5631417843f7733`, `n_test == 0`.
- Jalankan `python -m pytest -q` dan pastikan seluruh **22/22** pengujian lulus.

## Langkah 4 — Commit, Push, Pull Request, & Review Rekan
1. Periksa berkas yang akan di-commit memakai `git status` (pastikan tidak ada `.jpg`, `.npz`, `.pt`, atau `__pycache__`).
2. Jalankan perintah Git pada `FILE_YANG_HARUS_DI_GITHUB.md` untuk push ke cabang `123450073/sprint-2`.
3. Buka **Pull Request** ke `main` di `https://github.com/Viramhrani/capstone-dl-tim-7/pulls` dan minta minimal 1 rekan melakukan review (serta lakukan review untuk 1 PR rekan!).

## Langkah 5 — Pembaruan Workbench & Log Sprint 2
1. Tempel URL Pull Request pada kolom **Tautan** di kartu `#23` Workbench.
2. Kirim **Komentar Akhir / Pengajuan Review** dari `KOMENTAR_WORKBENCH.md` (ganti placeholder URL PR dengan tautan PR asli).
3. Pindahkan kartu `#23` dari **`Dikerjakan` → `Review`**.
4. Kirim **Log Sprint 2** di tab `Log Sprint` Workbench sebelum **`10 Desember 2026, 23.59 WIB`** (salin teks khusus `Monica Patricia Tanjung` dari `sprint/sprint-2/LOG_SPRINT_2.md` yang sudah menyebut nomor kartu `#23`).
