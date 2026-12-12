# Log Sprint 2 — Tim 7 (`Ruang Gerak` · Ruang Cerdas 5 Volt)

**Periode Sprint 2:** `7 Desember 2026 – 9 Desember 2026` *(dimulai lebih awal `6 Desember 2026`)*  
**Batas Akhir Pengisian Log Sprint 2 di Workbench:** **`10 Desember 2026, pukul 23.59 WIB`** *(tidak dapat disusulkan setelah jendela tutup)*  
**Format Resmi Workbench:** Setiap anggota wajib mengisi **3 kotak teks** (`Selesai`, `Berikutnya`, `Hambatan`, masing-masing **`≤ 600` karakter**) di tab `Log Sprint → Sprint 2` melalui akun Workbench masing-masing dan **wajib menyebut nomor kartu miliknya** (mis. `#20`, `#29`) agar terhitung penuh pada `B3 proses`.

---

## 1. Catatan Aktivitas Aktual Sprint 2 (Terverifikasi Lokal — 6 Desember 2026)

| Tanggal | Anggota | Backlog | Aktivitas Aktual | Hasil Terukur | Kendala | Bukti Lokal / Target Repo |
|---|---|---|---|---|---|---|
| 2026-12-06 | Monica (`123450073`) | `#25` | Audit instruksi Sprint 2, penambahan sakelar `A0/A1` & `LOPO-CV` non-uji di `src/protokol/data.py`, skrip uji geser independen `mutu.py`, pembaruan `PROTOKOL.md`, `pytest`, dan `data/acuan_hitungan.csv` | `mutu.py` **LULUS** (korelasi `-0,0086 → +0,7993`, `Cohen's d = 1,8767`); `22/22` `pytest` PASS; `data_hash` tetap `6ba5043ae5c45b7be5631417843f7733`; `P07–P08` tersegel | Konfirmasi manual 2 penghitung (`penghitung_a`/`penghitung_b`) di `data/acuan_hitungan.csv` & push PR cabang `123450073/sprint-2` masih perlu dilakukan oleh akun Monica | `src/protokol/data.py`, `mutu.py`, `PROTOKOL.md`, `tests/test_protokol_sprint2.py`, `reports/mutu-data.md`, `data/acuan_hitungan.csv` |
| 2026-12-06 | Vira (`122450129`) | `#20` | Penyempurnaan `TemporalCNN` (`BatchNorm1d → GroupNorm(8)` + `clamp(±10)`), eksperimen ablation (`A0/A1`, `P0/P1`, normalisasi, dilation, 12 sudut), 3 seed (`1,2,3`), dan LOPO-CV 6 non-uji | Kondisi `#47` sembuh (`14/14` voting); 3-seed **`0,9788 ± 0,0086`** (naik `+0,0429` dari S1); **#1 LOPO-CV `0,9748 ± 0,0333`**; latensi `3,35 ms` | Menunggu push PR `122450129/sprint-2` & review rekan sebelum pindah ke `Review` | `models/122450129/run.py`, `catatan.md`, `results/122450129/metrics.json`, `seeds_summary.json`, `reports/individu/122450129.md` |
| 2026-12-06 | Arya (`123450063`) | `#21` | Penyempurnaan `BiGRUKlasifikasi` (`clamp(±10)`), eksperimen ablation (`A0/A1`, `P0/P1`, `Bi/Uni`, `MeanMax/h_last`, 12 sudut), 3 seed (`1,2,3`), dan LOPO-CV 6 non-uji | 3-seed **`0,9747 ± 0,0092`** (`14/14` voting); LOPO `0,9610 ± 0,0365`; `MeanMax` unggul `+0,0333` atas `h_last`; `Uni-GRU` `0,9909` (`9,93 ms`) | Menunggu Arya login Workbench, push PR cabang `123450063/sprint-2`, dan review PR rekan | `models/123450063/run.py`, `catatan.md`, `results/123450063/metrics.json`, `seeds_summary.json`, `reports/individu/123450063.md` |
| 2026-12-06 | Salsabila (`123450070`) | `#22`, `#24` | Penambahan `clamp(±10)` & sakelar ablation pada `PatchTransformerKlasifikasi`, ablation non-DL (`RF` vs `RBF-SVM`, fitur sudut/koord, `class_weight`, `R0 vs R1`), 3 seed & LOPO-CV | Transformer **#1 DL 3-seed `0,9849 ± 0,0043`** (#2 LOPO `0,9722`); Non-DL RF 3-seed `0,9883 ± 0,0115` (LOPO `0,9639`, `103 ms`); `R1` turunkan MAE repetisi `4,214 → 1,143` | Menunggu Salsabila login Workbench, push PR `123450070/sprint-2`, dan review PR rekan | `models/123450070/run.py`, `catatan.md`, `src/pembanding/fitur_sendi_rf.py`, `catatan_non_dl.md`, `src/tim/hitung_repetisi.py` |
| 2026-12-06 | Monica (`123450073`) | `#23` | Penyempurnaan `TemporalAEKlasifikasi` (`GroupNorm(4) + w=0,15 + clamp(±10)`), ablation (`A0/A1`, `BN vs GN`, bobot `0/0,15/0,30`, `latent 8/12/24`), 3 seed & LOPO-CV | Kondisi `#47` sembuh (`14/14`), `val_recon_mse` turun 15,6× (`12,56 → 0,81`), 3-seed **`0,9786 ± 0,0047`**, LOPO `0,9705`, teringan `11.932` param & `2,29 ms` | Menunggu Monica login Workbench & push PR cabang `123450073/sprint-2` | `models/123450073/run.py`, `catatan.md`, `results/123450073/metrics.json`, `seeds_summary.json`, `reports/individu/123450073.md` |
| 2026-12-06 | Salsabila (`123450070`) | `#26` | Pembaruan `run_all.py` untuk multi-seed 6 jalur + `src/protokol/analisis.py` dan eksekusi penuh `python run_all.py --seeds 1 2 3` | `reports/hasil_komparasi.md` & `analisis_kesalahan.md` terbentuk; `6/6` `data_hash` konsisten `100%`; `n_test = 0`; `0` klip tertukar pada pasangan sulit di 4 jalur DL | Menunggu merge seluruh PR anggota `#20`–`#25` ke `main` di GitHub | `run_all.py`, `src/protokol/analisis.py`, `reports/hasil_komparasi.md`, `reports/analisis_kesalahan.md` |
| 2026-12-06 | Arya (`123450063`) | `#27` | Ekspor Purwarupa B-min hibrida (`CNN GroupNorm ONNX` + `R1` hitung puncak), uji ekuivalensi PyTorch vs ONNX, benchmark CPU + MediaPipe, & 5 contoh validasi | `model_klasifikasi.onnx` **`184,19 KB`** (`186,38 KB` total), **`0,606 ms/klip`**, `100%` cocok PyTorch (`max_diff 1e-6`), `R1` `~3,00 ms`, MediaPipe `138,7 ms/frame`, `14/14` val benar | Belum di-push ke cabang GitHub Arya | `purwarupa/ekspor_bmin.py`, `inferensi.py`, `model_klasifikasi.onnx`, `normalisasi.json`, `ringkasan_bmin.json` |
| 2026-12-06 | Salsabila (`123450070`) | `#28` | Perapihan `README.md` Portofolio, `.gitignore`, `requirements.txt` terkunci, grafik ringkasan tanpa wajah, dan pengujian klon bersih | `README.md` lengkap (`Cara menjalankan ulang`, 3-seed, B-min, 5 contoh, batas data); uji klon bersih terverifikasi (lihat log `#28`) | Impor draf di `sd.itera.ac.id/portofolio/` menunggu merge ke `main` & tautan OAuth GitHub | `README.md`, `requirements.txt`, `.gitignore`, `reports/grafik_sprint2_ringkasan.png`, log klon bersih `#28` |
| 2026-12-06 | Vira (`122450129`) | `#29` | Pengisian Sprint Goal Sprint 2, penyusunan `reports/tim.md` (6 bagian), pembaruan `AI_LOG.md` (4/4 NIM), paket `sprint/sprint-2/`, & sinkronisasi Workbench | `reports/tim.md`, `AI_LOG.md`, dan seluruh 10 paket backlog di `sprint/sprint-2/` selesai & konsisten dengan angka `results/` | Menunggu 3 anggota lain (Arya, Salsabila, Monica) mengisi Log Sprint 2 & buka PR lewat akun masing-masing | `reports/tim.md`, `AI_LOG.md`, `sprint/sprint-2/` |

---

## 2. Teks Siap Tempel untuk Log Sprint 2 Workbench (`≤ 600` Karakter per Kotak)

*(Setiap anggota wajib menyalin dan mengirim lewat akun Workbench masing-masing sebelum `10 Des 2026, 23.59 WIB`, serta menyesuaikan tautan PR setelah push.)*

### A. Vira Putri Maharani (`122450129` — `#20`, `#29`)
- **Selesai:**
  `Tuntas pengerjaan lokal #20 & #29 (holdout P07-P08 tersegel n_test=0, hash 6ba5043ae5c45b7be5631417843f7733). #20 CNN: ganti BatchNorm1d->GroupNorm(8)+clamp(±10) sembuhkan #47 (voting 14/14), 3-seed F1 0.9788±0.0086, #1 LOPO-CV 6 non-uji 0.9748±0.0333, ablation A0/A1 (0.2149->0.9725), P0/P1 (0.7927->0.9725), dilation & 12 sudut tercatat di models/122450129/catatan.md. #29: Sprint Goal terisi, reports/tim.md (6 bagian) & AI_LOG.md (4/4 NIM) lengkap.`
- **Berikutnya:**
  `Push cabang 122450129/sprint-2 ke GitHub, buka PR #20/#29, review PR rekan (#21-#28), kawal merge ke main & uji klon bersih #28, pastikan seluruh 4 anggota mengisi Log Sprint 2 sebelum 10 Des 23.59 WIB, serta siapkan Uji Purwarupa 9 Des dan Wawancara Tim B1.`
- **Hambatan:**
  `Menunggu rekan (Arya, Salsabila, Monica) login Workbench, push PR masing-masing, konfirmasi silang manual 2 penghitung di data/acuan_hitungan.csv, serta impor draf Portofolio setelah semua PR ter-merge ke main.`

### B. Arya Muda Siregar (`123450063` — `#21`, `#27`)
- **Selesai:**
  `Selesai lokal #21 & #27 (n_test=0, hash 6ba5043ae5c45b7be5631417843f7733). #21 RNN Bi-GRU+clamp(±10): 3-seed F1 0.9747±0.0092 (voting 14/14), LOPO-CV 0.9610±0.0365, ablation A0/A1 (0.2391->0.9805), P0/P1 (0.8718->0.9805), Uni-GRU (0.9909, 9.93ms), MeanMax vs h_last (0.9805 vs 0.9472) di models/123450063/catatan.md. #27 B-min: ekspor hibrida CNN ONNX (184.19 KB, 0.606 ms/klip, 100% cocok PyTorch) + hitung puncak R1 (~3 ms), MediaPipe 138.7 ms/frame, 14/14 val benar.`
- **Berikutnya:**
  `Push cabang 123450063/sprint-2 berisi models/123450063 & purwarupa/, buka PR ke main, review 1 PR rekan, lengkapi konfirmasi manual penghitung_a di data/acuan_hitungan.csv bersama Monica, lalu tempel URL PR dan pindahkan #21 & #27 dari Dikerjakan ke Review.`
- **Hambatan:**
  `Konfirmasi manual 2 penghitung di data/acuan_hitungan.csv masih perlu dicek silang bersama Monica, dan inferensi live CPU MediaPipe (~138.7 ms/frame) membuat streaming laptop disarankan pada 5 fps.`

### C. Salsabila Putri Maharani (`123450070` — `#22`, `#24`, `#26`, `#28`)
- **Selesai:**
  `Selesai lokal #22, #24, #26, #28 (n_test=0, hash 6ba5043ae5c45b7be5631417843f7733). #22 Transformer tetap ramping (32.692 param): #1 DL 3-seed F1 0.9849±0.0043, #2 LOPO 0.9722, ablation A0/A1, P0/P1, Patch 1/5/10, SinPE vs NoPE (-0.018). #24 Non-DL RF 3-seed 0.9883±0.0115 (103 ms) vs RBF-SVM (4.4 ms, LOPO 0.927) & hitung puncak R0 (MAE 4.214) vs R1 (1.143). #26 run_all.py --seeds 1 2 3 & analisis.py lulus. #28 README Portofolio & uji klon bersih selesai.`
- **Berikutnya:**
  `Push cabang 123450070/sprint-2, buka PR #22/#24, review & merge seluruh PR anggota ke main (#26), jalankan ulang run_all.py --seeds 1 2 3 di main, lalu impor repo publik sebagai draf di sd.itera.ac.id/portofolio/ dan tempel tautannya di komentar #28.`
- **Hambatan:**
  `Finalisasi merge #26 di main dan impor draf Portofolio #28 menunggu seluruh PR anggota (#20-#25, #27) masuk ke main.`

### D. Monica Patricia Tanjung (`123450073` — `#25`, `#23`)
- **Selesai:**
  `Selesai lokal #25 & #23 (n_test=0, hash 6ba5043ae5c45b7be5631417843f7733). #25 Protokol L2: tambah sakelar A0/A1 & LOPO non-uji di src/protokol/data.py, uji geser independen mutu.py LULUS (korelasi -0.0086->+0.7993), 22/22 pytest PASS, PROTOKOL.md Sprint 2 & draf data/acuan_hitungan.csv (14 kondisi val). #23 AE: ganti BatchNorm->GroupNorm(4)+w=0.15+clamp(±10) sembuhkan #47 (MSE 12.56->0.81), 3-seed F1 0.9786±0.0047, LOPO 0.9705, teringan 11.932 param (2.29 ms).`
- **Berikutnya:**
  `Push cabang 123450073/sprint-2 berisi src/protokol/, tests/, data/acuan_hitungan.csv, & models/123450073/, buka PR ke main, review 1 PR rekan, verifikasi manual kolom penghitung_b bersama Arya, dan pindahkan #25 & #23 dari Dikerjakan ke Review.`
- **Hambatan:**
  `Kolom penghitung_a & penghitung_b di data/acuan_hitungan.csv masih menunggu verifikasi manual silang dengan Arya; holdout P07-P08 tetap disegel ketat hingga pasca-Sprint 2.`
