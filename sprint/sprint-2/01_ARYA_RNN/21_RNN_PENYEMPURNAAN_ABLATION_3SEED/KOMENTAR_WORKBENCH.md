# Template Komentar Workbench — Backlog `#21` (Arya Muda Siregar)

**Halaman Workbench:** https://sd.itera.ac.id/workbench/capstone/tim/tim_61f8f0b37084  
**Kartu:** `#21` — [RNN] Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir  
**Aturan Alur Status (`B3 Proses`):** Pastikan kartu melewati **`Backlog` → `Dikerjakan` → `Review`**. Jangan memindahkan kartu ke `Review` sebelum Pull Request benar-benar tersedia di GitHub, dan jangan menandai `Selesai` sendiri sebelum persetujuan pembimbing.

---

## A. Komentar Awal *(kirim saat memindahkan kartu ke `Dikerjakan`)*
> Mulai mengerjakan #21 (Jalur RNN Bi-GRU Sprint 2): menambahkan stabilisasi clamp(±10) dan sakelar ablation (A0 vs A1, P0 vs P1, Bi-GRU vs Uni-GRU, MeanMax vs h_last, 12 sudut pose), serta melatih 3 seed (1, 2, 3) pada protokol L2 tanpa menyentuh holdout P07-P08.

---

## B. Komentar Progres *(kirim setelah verifikasi lokal / sebelum push PR)*
> Eksperimen lokal #21 selesai: Bi-GRU 3-seed meraih val_macro_f1 = 0,9747 ± 0,0092 (Seed 1: 0,9805; Seed 2: 0,9618; Seed 3: 0,9819; voting kondisi 14/14, n_test=0, data_hash=6ba5043ae5c45b7be5631417843f7733), LOPO-CV 6 non-uji 0,9610 ± 0,0365. Ablation utama: A0 (0,2391) -> A1 (0,9805), P0 piksel (0,8718) -> P1 pose (0,9805), MeanMax (0,9805) vs h_last (0,9472), Uni-GRU (0,9909, 9,93 ms). Sedang menyiapkan push cabang 123450063/sprint-2 dan PR ke main.

---

## C. Komentar Akhir / Pengajuan Review *(kirim SETELAH PR dibuka di GitHub & ganti placeholder URL PR)*
> Pekerjaan #21 selesai & siap review: penyempurnaan RNN Bi-GRU, 5 kelompok ablation di models/123450063/catatan.md, dan konfigurasi akhir 3 seed (val_macro_f1 = 0,9747 ± 0,0092, LOPO-CV 0,9610 ± 0,0365, data_hash = 6ba5043ae5c45b7be5631417843f7733, n_test = 0). Bukti PR: [TEMPEL_URL_PR_123450063_SETELAH_PUSH]. Mohon review.
