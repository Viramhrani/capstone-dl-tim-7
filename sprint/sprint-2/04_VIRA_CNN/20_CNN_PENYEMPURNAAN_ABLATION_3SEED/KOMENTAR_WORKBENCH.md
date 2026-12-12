# Template Komentar Workbench — Backlog `#20` (Vira Putri Maharani)

**Halaman Workbench:** https://sd.itera.ac.id/workbench/capstone/tim/tim_61f8f0b37084  
**Kartu:** `#20` — [CNN] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir  
**Aturan Alur Status (`B3 Proses`):** Pastikan kartu melewati **`Backlog` → `Dikerjakan` → `Review`**. Jangan memindahkan kartu ke `Review` sebelum Pull Request benar-benar tersedia di GitHub, dan jangan menandai `Selesai` sendiri sebelum persetujuan pembimbing.

---

## A. Komentar Awal *(kirim saat memindahkan kartu ke `Dikerjakan`)*
> Mulai mengerjakan #20 (Jalur CNN Sprint 2): mengganti BatchNorm1d -> GroupNorm(8) + clamp(±10) untuk menyembuhkan Kondisi #47, menjalankan ablation (A0/A1, P0/P1, normalisasi, dilation, 12 sudut), serta 3 seed (1, 2, 3) & LOPO-CV 6 non-uji tanpa menyentuh holdout P07-P08.

---

## B. Komentar Progres *(kirim setelah verifikasi lokal / sebelum push PR)*
> Eksperimen lokal #20 selesai: TemporalCNN GroupNorm(8)+clamp(±10) menyembuhkan #47 sepenuhnya (voting 14/14), meraih 3-seed val_macro_f1 = 0,9788 ± 0,0086 (naik +0,0429 dr S1; Seed 1: 0,9725; Seed 2: 0,9730; Seed 3: 0,9909; n_test=0; data_hash=6ba5043ae5c45b7be5631417843f7733), dan peringkat #1 LOPO-CV 6 non-uji sebesar 0,9748 ± 0,0333 (terpilih untuk Purwarupa B-min ONNX #27). Seluruh 5 kelompok ablation tercatat di models/122450129/catatan.md. Sedang menyiapkan push & PR ke main.

---

## C. Komentar Akhir / Pengajuan Review *(kirim SETELAH PR dibuka di GitHub & ganti placeholder URL PR)*
> Pekerjaan #20 selesai & siap review: penyempurnaan CNN GroupNorm+clamp, 5 kelompok ablation di models/122450129/catatan.md, 3 seed 0,9788 ± 0,0086, #1 LOPO-CV 0,9748 ± 0,0333, data_hash = 6ba5043ae5c45b7be5631417843f7733, n_test = 0. PR: [TEMPEL_URL_PR_122450129_SETELAH_PUSH]. Mohon review.
