# File yang Harus Diunggah ke GitHub — Backlog `#29` (Vira Putri Maharani)

**Repositori Target:** https://github.com/Viramhrani/capstone-dl-tim-7  
**Cabang Kerja Anggota:** `122450129/sprint-2`  
**Status Upload Saat Ini:** Siap & terverifikasi lokal pada cabang integrasi `122450129/sprint-2` (**belum di-push ke cabang `122450129/sprint-2` / `main`** agar setiap anggota mengunggah lewat akun GitHub miliknya sendiri).

| No. | Nama File | Format | Fungsi | Lokasi Repository | Wajib Upload? |
|---:|---|---|---|---|---|
| 1 | `tim.md` | `.md` | Laporan komparasi tim Sprint 2 (6 bagian resmi pembimbing) | `reports/tim.md` | Wajib |
| 2 | `AI_LOG.md` | `.md` | Log pemakaian AI jujur seluruh 4 anggota (wajib dinilai) | `AI_LOG.md` | Wajib |
| 3 | `sprint-2/` | `folder` | Paket lengkap panduan, status backlog, log, dan artefak Sprint 2 | `sprint/sprint-2/` | Disarankan |

## Berkas yang DILARANG Diunggah
- Foto/citra mentah (`data/tim07_web-*/kamera/*.jpg`), arsip sensor besar, `data/pose_sesi_16nov.npz`, `data/fitur_piksel_non_uji_16nov.npz`, `data/pose_landmarker_lite.task`, `*.pt/*.pth`, `.venv/`, `__pycache__/`, maupun token/sandi.
- Jangan mengubah `src/common/` dan jangan menghapus `sprint/sprint-1/`.

## Perintah Git untuk Commit & Push
```bash
git checkout 122450129/sprint-2
git add reports/tim.md AI_LOG.md sprint/sprint-2/
git commit -m "docs(122450129): laporan tim 6 bagian, AI_LOG 4 anggota, & paket Sprint 2 (#29)"
git push -u origin 122450129/sprint-2
```

Setelah push berhasil, buka Pull Request ke `main` di https://github.com/Viramhrani/capstone-dl-tim-7/pulls lalu salin tautan PR asli ke komentar kartu `#29` di Workbench.
