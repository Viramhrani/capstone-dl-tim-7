# Langkah Pengerjaan Teknis — Backlog `#27` (Arya Muda Siregar)

## Langkah 1 — Persiapan Lingkungan & Cabang Git
1. Pastikan berada di root repositori `C:\Users\asus\workbench-workspace\capstone-dl-tim-7`.
2. Pastikan berkas data primer (`data/label_sesi_16nov.csv` dan `data/pose_sesi_16nov.npz`) ada di folder `data/` tanpa mengubah isinya.
3. Login ke Workbench ITERA menggunakan akun pribadi (`123450063`), buka kartu **`#27`**, dan pindahkan status dari **`Backlog` → `Dikerjakan`** *(wajib untuk nilai alur `B3 proses`)*, lalu kirim **Komentar Awal** dari `KOMENTAR_WORKBENCH.md`.

## Langkah 2 — Menjalankan Kode & Verifikasi Lokal
Jalankan perintah berikut dari root repositori:
```bash
python purwarupa/ekspor_bmin.py --jalur cnn --seed 1 --mediapipe-ms-per-frame 138.7
python purwarupa/inferensi.py --kondisi 3 6 43 45 47
python purwarupa/inferensi.py --semua-validasi
```

## Langkah 3 — Memeriksa Output yang Diharapkan
Cocokkan hasil terminal dan berkas luaran terhadap hasil terverifikasi berikut:
- **Jalur B-min Terpilih (Hibrida):** `TemporalCNN GroupNorm (122450129)` ONNX (#1 LOPO-CV `0,9748 ± 0,0333`, 3-seed `0,9788 ± 0,0086`, `14/14`) + `src/tim/hitung_repetisi.py` (`R1`, MAE `1,143` vs `R0 4,214`).
- **Ukuran Artefak:** `purwarupa/model_klasifikasi.onnx` = **`184,19 KB`** + `normalisasi.json` `2,19 KB` = **`186,38 KB` total**.
- **Ekuivalensi Numerik PyTorch vs ONNX:** **`100,0%` cocok** pada `112` klip validasi (`max_diff = 1e-6`).
- **Latensi CPU:** ONNX 1 klip **`0,606 ms`** (~170× lebih cepat dari RF `103,33 ms`), hitung puncak `R1` **`~3,00 ms`**, dan *bottleneck* MediaPipe Pose terukur **`138,7 ms/frame`** pada `640×480` (disarankan `5 fps` live).
- **5 Contoh Validasi (`#3, #6, #43, #45, #47`, tanpa wajah):** `5/5` kelas benar (`#3`: 6 vs 6; `#6`: 8 vs 9; `#43`: 1 vs 1; `#45`: 21 vs 18; `#47`: 6 vs 6); total seluruh validasi **`14/14` benar**.

Pengecekan wajib:
- Jalankan `python purwarupa/inferensi.py --kondisi 3 6 43 45 47` dan `python -m pytest -q`: pastikan tabel 5 contoh muncul tanpa error dan `test_purwarupa_bmin_onnx_valid` PASS.
- Jalankan `python -m pytest -q` dan pastikan seluruh **22/22** pengujian lulus.

## Langkah 4 — Commit, Push, Pull Request, & Review Rekan
1. Periksa berkas yang akan di-commit memakai `git status` (pastikan tidak ada `.jpg`, `.npz`, `.pt`, atau `__pycache__`).
2. Jalankan perintah Git pada `FILE_YANG_HARUS_DI_GITHUB.md` untuk push ke cabang `123450063/sprint-2`.
3. Buka **Pull Request** ke `main` di `https://github.com/Viramhrani/capstone-dl-tim-7/pulls` dan minta minimal 1 rekan melakukan review (serta lakukan review untuk 1 PR rekan!).

## Langkah 5 — Pembaruan Workbench & Log Sprint 2
1. Tempel URL Pull Request pada kolom **Tautan** di kartu `#27` Workbench.
2. Kirim **Komentar Akhir / Pengajuan Review** dari `KOMENTAR_WORKBENCH.md` (ganti placeholder URL PR dengan tautan PR asli).
3. Pindahkan kartu `#27` dari **`Dikerjakan` → `Review`**.
4. Kirim **Log Sprint 2** di tab `Log Sprint` Workbench sebelum **`10 Desember 2026, 23.59 WIB`** (salin teks khusus `Arya Muda Siregar` dari `sprint/sprint-2/LOG_SPRINT_2.md` yang sudah menyebut nomor kartu `#27`).
