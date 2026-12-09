# Template Komentar Workbench — Backlog `#24` (Salsabila Putri Maharani)

**Halaman Workbench:** https://sd.itera.ac.id/workbench/capstone/tim/tim_61f8f0b37084  
**Kartu:** `#24` — Pembanding non-DL: ablation dan tiga seed pada protokol Sprint 2  
**Aturan Alur Status (`B3 Proses`):** Pastikan kartu melewati **`Backlog` → `Dikerjakan` → `Review`**. Jangan memindahkan kartu ke `Review` sebelum Pull Request benar-benar tersedia di GitHub, dan jangan menandai `Selesai` sendiri sebelum persetujuan pembimbing.

---

## A. Komentar Awal *(kirim saat memindahkan kartu ke `Dikerjakan`)*
> Mulai mengerjakan #24 (Pembanding Non-DL Sprint 2): melatih RF 3 seed (1, 2, 3), melakukan ablation fitur (36/12 sudut/24 koordinat), class_weight, RF vs RBF-SVM ringan, serta evaluasi hitung puncak repetisi R0 vs R1 pada data/acuan_hitungan.csv.

---

## B. Komentar Progres *(kirim setelah verifikasi lokal / sebelum push PR)*
> Eksperimen lokal #24 selesai: Non-DL RF 3-seed = 0,9883 ± 0,0115 (103,33 ms/klip; LOPO-CV 0,9639 ± 0,0494), Baseline MLP 3-seed = 0,8651 ± 0,0145, RBF-SVM ringan 4,38 ms (F1 0,9223 pada 12 sudut; LOPO 0,9270). Ablation A0->A1 (0,1396->0,9726), P0->P1 (0,6863->0,9726), dan hitung puncak R0 (MAE 4,214) vs R1 (MAE 1,143) tercatat di src/pembanding/catatan_non_dl.md.

---

## C. Komentar Akhir / Pengajuan Review *(kirim SETELAH PR dibuka di GitHub & ganti placeholder URL PR)*
> Pekerjaan #24 selesai: results/pembanding_rf & results/baseline valid untuk 3 seed (data_hash 6ba5043ae5c45b7be5631417843f7733, n_test=0), seluruh ablation tercatat di src/pembanding/catatan_non_dl.md, dan tercantum di reports/hasil_komparasi.md. PR: [TEMPEL_URL_PR_123450070_SETELAH_PUSH]. Mohon review.
