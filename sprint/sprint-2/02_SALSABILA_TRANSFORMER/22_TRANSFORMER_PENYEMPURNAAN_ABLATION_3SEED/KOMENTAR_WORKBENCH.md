# Template Komentar Workbench — Backlog `#22` (Salsabila Putri Maharani)

**Halaman Workbench:** https://sd.itera.ac.id/workbench/capstone/tim/tim_61f8f0b37084  
**Kartu:** `#22` — [Transformer] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir  
**Aturan Alur Status (`B3 Proses`):** Pastikan kartu melewati **`Backlog` → `Dikerjakan` → `Review`**. Jangan memindahkan kartu ke `Review` sebelum Pull Request benar-benar tersedia di GitHub, dan jangan menandai `Selesai` sendiri sebelum persetujuan pembimbing.

---

## A. Komentar Awal *(kirim saat memindahkan kartu ke `Dikerjakan`)*
> Mulai mengerjakan #22 (Jalur Transformer Sprint 2): menjaga model tetap ramping (32.692 param), menambah clamp(±10) & sakelar ablation (A0/A1, P0/P1, patch 1/5/10, SinPE vs NoPE, token 12 sudut pose), serta melatih 3 seed (1, 2, 3) tanpa menyentuh holdout P07-P08.

---

## B. Komentar Progres *(kirim setelah verifikasi lokal / sebelum push PR)*
> Eksperimen lokal #22 selesai: Patchify Transformer meraih peringkat #1 DL di split tetap 3-seed val_macro_f1 = 0,9849 ± 0,0043 (Seed 1: 0,9819; Seed 2: 0,9818; Seed 3: 0,9909; voting 14/14, 3,31 ms/klip, n_test=0) dan #2 LOPO-CV 0,9722 ± 0,0427. Ablation: A0 (0,2567) -> A1 (0,9819), P0 (0,8411) -> P1 (0,9819), SinPE vs NoPE (0,9819 vs 0,9639), Patch 1/5/10 & token 12 sudut (0,9725) tercatat di models/123450070/catatan.md.

---

## C. Komentar Akhir / Pengajuan Review *(kirim SETELAH PR dibuka di GitHub & ganti placeholder URL PR)*
> Pekerjaan #22 selesai & siap review: Patchify Transformer ramping (32.692 param), 5 kelompok ablation di catatan.md, 3 seed 0,9849 ± 0,0043, LOPO 0,9722 ± 0,0427, data_hash = 6ba5043ae5c45b7be5631417843f7733, n_test = 0. PR: [TEMPEL_URL_PR_123450070_SETELAH_PUSH]. Mohon review.
