# Template Komentar Workbench — Backlog `#27` (Arya Muda Siregar)

**Halaman Workbench:** https://sd.itera.ac.id/workbench/capstone/tim/tim_61f8f0b37084  
**Kartu:** `#27` — Purwarupa B-min: jalur terpilih diekspor, ukuran dan latensi dicatat, 3–5 contoh inferensi  
**Aturan Alur Status (`B3 Proses`):** Pastikan kartu melewati **`Backlog` → `Dikerjakan` → `Review`**. Jangan memindahkan kartu ke `Review` sebelum Pull Request benar-benar tersedia di GitHub, dan jangan menandai `Selesai` sendiri sebelum persetujuan pembimbing.

---

## A. Komentar Awal *(kirim saat memindahkan kartu ke `Dikerjakan`)*
> Mulai mengerjakan #27 (Purwarupa B-min): mengekspor jalur klasifikasi terpilih berdasarkan 3-seed, LOPO-CV, ukuran, dan latensi ke ONNX, menggabungkannya dengan hitung puncak pose R1, dan menyiapkan 5 contoh inferensi validasi tanpa wajah.

---

## B. Komentar Progres *(kirim setelah verifikasi lokal / sebelum push PR)*
> Purwarupa B-min hibrida terverifikasi lokal: jalur terpilih TemporalCNN GroupNorm (122450129, #1 LOPO-CV 0,9748 ± 0,0333) diekspor ke purwarupa/model_klasifikasi.onnx (184,19 KB; 186,38 KB total dgn normalisasi.json), ekuivalensi 100% dgn PyTorch (max_diff=1e-6), latensi CPU ONNX 0,606 ms/klip + hitung puncak R1 ~3,00 ms (bottleneck MediaPipe Pose 138,7 ms/frame pada 640x480 -> disarankan 5 fps). Semua 14/14 kondisi validasi P05-P06 benar, 5 contoh (#3,#6,#43,#45,#47) sudah masuk README.md & reports/tim.md.

---

## C. Komentar Akhir / Pengajuan Review *(kirim SETELAH PR dibuka di GitHub & ganti placeholder URL PR)*
> Purwarupa B-min (#27) selesai: artefak ONNX (184,19 KB, 0,606 ms/klip) + purwarupa/inferensi.py + alasan pemilihan (LOPO #1, latensi ~170x lebih cepat dr RF, privasi pose) + 5 contoh validasi tanpa wajah sudah tersedia di repo dan README.md. PR: [TEMPEL_URL_PR_123450063_SETELAH_PUSH]. Mohon review.
