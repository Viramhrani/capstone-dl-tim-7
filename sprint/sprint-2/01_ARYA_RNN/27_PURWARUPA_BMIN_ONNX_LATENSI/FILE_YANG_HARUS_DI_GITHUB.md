# File yang Harus Diunggah ke GitHub — Backlog `#27` (Arya Muda Siregar)

**Repositori Target:** https://github.com/Viramhrani/capstone-dl-tim-7  
**Cabang Kerja Anggota:** `123450063/sprint-2`  
**Status Upload Saat Ini:** Siap & terverifikasi lokal pada cabang integrasi `122450129/sprint-2` (**belum di-push ke cabang `123450063/sprint-2` / `main`** agar setiap anggota mengunggah lewat akun GitHub miliknya sendiri).

| No. | Nama File | Format | Fungsi | Lokasi Repository | Wajib Upload? |
|---:|---|---|---|---|---|
| 1 | `ekspor_bmin.py` | `.py` | Skrip ekspor ONNX + verifikasi ekuivalensi + benchmark CPU | `purwarupa/ekspor_bmin.py` | Wajib |
| 2 | `inferensi.py` | `.py` | Skrip inferensi mandiri ONNX + hitung repetisi R1 | `purwarupa/inferensi.py` | Wajib |
| 3 | `model_klasifikasi.onnx` | `.onnx` | Model CNN GroupNorm ONNX terkompilasi (184,19 KB) | `purwarupa/model_klasifikasi.onnx` | Wajib |
| 4 | `normalisasi.json` | `.json` | Parameter z-score X_train (P01–P04) & metadata kelas | `purwarupa/normalisasi.json` | Wajib |
| 5 | `ringkasan_bmin.json` | `.json` | Catatan terukur ukuran KB, latensi ms, & 5 contoh validasi | `purwarupa/ringkasan_bmin.json` | Wajib |

## Berkas yang DILARANG Diunggah
- Foto/citra mentah (`data/tim07_web-*/kamera/*.jpg`), arsip sensor besar, `data/pose_sesi_16nov.npz`, `data/fitur_piksel_non_uji_16nov.npz`, `data/pose_landmarker_lite.task`, `*.pt/*.pth`, `.venv/`, `__pycache__/`, maupun token/sandi.
- Jangan mengubah `src/common/` dan jangan menghapus `sprint/sprint-1/`.

## Perintah Git untuk Commit & Push
```bash
git checkout 123450063/sprint-2
git add purwarupa/ekspor_bmin.py purwarupa/inferensi.py purwarupa/model_klasifikasi.onnx purwarupa/normalisasi.json purwarupa/ringkasan_bmin.json
git commit -m "feat(123450063): purwarupa B-min hibrida CNN ONNX + hitung repetisi R1 (#27)"
git push -u origin 123450063/sprint-2
```

Setelah push berhasil, buka Pull Request ke `main` di https://github.com/Viramhrani/capstone-dl-tim-7/pulls lalu salin tautan PR asli ke komentar kartu `#27` di Workbench.
