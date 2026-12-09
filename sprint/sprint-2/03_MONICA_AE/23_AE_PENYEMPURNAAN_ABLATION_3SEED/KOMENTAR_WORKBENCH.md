# Template Komentar Workbench — Backlog `#23` (Monica Patricia Tanjung)

**Halaman Workbench:** https://sd.itera.ac.id/workbench/capstone/tim/tim_61f8f0b37084  
**Kartu:** `#23` — [AE] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir  
**Aturan Alur Status (`B3 Proses`):** Pastikan kartu melewati **`Backlog` → `Dikerjakan` → `Review`**. Jangan memindahkan kartu ke `Review` sebelum Pull Request benar-benar tersedia di GitHub, dan jangan menandai `Selesai` sendiri sebelum persetujuan pembimbing.

---

## A. Komentar Awal *(kirim saat memindahkan kartu ke `Dikerjakan`)*
> Mulai mengerjakan #23 (Jalur Autoencoder Sprint 2): mengganti BatchNorm1d -> GroupNorm(4) + clamp(±10) + setel bobot rekonstruksi untuk memperbaiki Kondisi #47 & lonjakan MSE, menjalankan ablation (A0/A1, BN vs GN, bobot rekonstruksi, dimensi laten), dan 3 seed (1, 2, 3) tanpa menyentuh holdout P07-P08.

---

## B. Komentar Progres *(kirim setelah verifikasi lokal / sebelum push PR)*
> Eksperimen lokal #23 selesai: TemporalAE GroupNorm(4)+w=0,15+clamp(±10) (hanya 11.932 param, 2,29 ms) menyembuhkan #47 sepenuhnya -> 3-seed val_macro_f1 = 0,9786 ± 0,0047 (naik +0,0536 dr S1; voting 14/14; val_recon_mse turun 15,6x dr 12,56 ke 0,81; n_test=0), LOPO-CV 0,9705 ± 0,0396. Seluruh tabel ablation (A0/A1, BN vs GN, w=0/0,15/0,30, latent=8/12/24) tercatat di models/123450073/catatan.md.

---

## C. Komentar Akhir / Pengajuan Review *(kirim SETELAH PR dibuka di GitHub & ganti placeholder URL PR)*
> Pekerjaan #23 selesai & siap review: penyempurnaan Autoencoder GroupNorm (11.932 param, 2,29 ms), 4 kelompok ablation di catatan.md, 3 seed 0,9786 ± 0,0047, LOPO 0,9705 ± 0,0396, data_hash = 6ba5043ae5c45b7be5631417843f7733, n_test = 0. PR: [TEMPEL_URL_PR_123450073_SETELAH_PUSH]. Mohon review.
