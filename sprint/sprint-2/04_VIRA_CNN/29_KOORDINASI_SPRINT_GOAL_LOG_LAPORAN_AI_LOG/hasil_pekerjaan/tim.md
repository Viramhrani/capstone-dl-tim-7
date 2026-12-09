# Laporan Tim — Tim 7 (`Ruang Gerak` · Ruang Cerdas 5 Volt, Sprint 2)

**Kasus:** Penghitung Repetisi Peregangan Meja Kerja (*Desk Stretch Repetition Counter*)  
**Pembimbing:** Ahmad Luky Ramdani · **Pengelola Meja:** Pak Ardika Satria  
**Repositori:** https://github.com/Viramhrani/capstone-dl-tim-7  
**Status Data Tim:** **L2** *(data menjawab pertanyaan setelah koreksi geser `28,0–46,0 s` dan pembuangan 8 kondisi ekor blok)*

Dokumen ini disusun dalam **enam bagian** sesuai kerangka resmi Sprint 2. Seluruh angka metrik pada bagian Hasil ditarik langsung dari berkas valid `results/*/metrics.json`, `results/*/seeds_summary.json`, `results/ablation_sprint2/ringkasan_ablasi.json`, `results/hitung_repetisi/metrics_repetisi.json`, dan `purwarupa/ringkasan_bmin.json` (data uji holdout **`P07–P08` tersegel penuh, `n_test = 0`**). Interpretasi dan dugaan ditandai secara eksplisit terpisah dari fakta terukur.

![Ringkasan Evaluasi Sprint 2 Tim 7 — Pose 33 Titik Tanpa Wajah](grafik_sprint2_ringkasan.png)

---

## 1. Ringkasan

- **Kasus:** Klasifikasi 4 jenis latihan peregangan meja kerja (*angkat kedua lengan, peregangan pergelangan, putar bahu, putar leher pelan*) **dan** penghitungan jumlah repetisi dari kamera web 10 fps tanpa menyimpan wajah partisipan.
- **Temuan satu kalimat Sprint 2 (fakta terukur):** Dengan koreksi geser `28,0–46,0 s` dan 36 fitur pose 33 titik MediaPipe, keempat jalur Deep Learning mencapai voting kondisi sempurna `14/14` pada validasi `P05–P06` (`Transformer` `0,9849 ± 0,0043` 3-seed; `1D-CNN GroupNorm` unggul #1 pada `LOPO-CV` 6 non-uji sebesar **`0,9748 ± 0,0333`** dengan artefak ONNX `184,19 KB` & latensi **`0,61 ms/klip`**), sementara penaksir puncak sudut adaptif `R1` memangkas MAE hitungan repetisi dari `4,214` (`R0`) dan `5,643` (asumsi naif 10) menjadi **`1,143`** pada `14` kondisi validasi `data/acuan_hitungan.csv` *(status draf audit kurva pose menunggu konfirmasi silang 2 penghitung manusia)*.

---

## 2. Protokol

Protokol beku ditulis lengkap di `src/protokol/PROTOKOL.md`, diuji otomatis oleh **`22/22` pengujian `python -m pytest -q`** dan **`python -m src.protokol.mutu` (`LULUS`)**:

1. **Sumber & Koreksi Geser (`L2`):** Arsip primer asli **16 November 2026 (`simulasi = false`)** — `tim07/sesi-20261116-155014` (`label.csv`, 64 kondisi) dan `tim07/web-20261116-155020-4dc5` (`19.137` foto `640×480 @ 10 fps`). Uji mutu independen (bukan dari F1 model akhir) membuktikan korelasi fisik antara label `angkat kedua lengan` dan sinyal elevasi pergelangan melonjak dari **`-0,0086`** (`A0`, tanpa koreksi) menjadi **`+0,7993`** (`Cohen's d = 1,8767`) pada jendela bersih **`28,0–46,0 s`** (`A1`, `180` frame), dengan membuang 8 kondisi ekor blok (`pos 7`: `#8, #16, ..., #64`) sehingga `56` kondisi bersih memiliki deteksi pose **`100,0%`**. Sprint 2 memakai data Sprint 1 **apa adanya** tanpa pengambilan ulang.
2. **Representasi Masukan (Privasi Terjaga):** **MediaPipe `PoseLandmarker Lite` (`mediapipe==1.2.3`)** mengekstrak `33` titik pose yang diringkas menjadi **`36` fitur biomekanik tubuh atas** (`24` koordinat relatif pusat bahu + `12` sudut sendi & orientasi kepala) di `data/pose_sesi_16nov.npz` (`7,28 MB`). Tidak ada foto wajah di repositori maupun laporan.
3. **Split Independen Per Partisipan & Validasi Silang:**
   - **Split tetap beku (`data_hash = 6ba5043ae5c45b7be5631417843f7733`):** Latih `P01–P04` (`28` kondisi / `224` klip `[40, 36]`), Validasi `P05–P06` (`14` kondisi / `112` klip), Uji holdout **`P07–P08`** (`14` kondisi / `112` klip — **TERSEGEL di Sprint 2, `n_test = 0`**). *(Catatan: Tim 7 mempertahankan pembagian holdout `P07–P08` yang telah dikunci sejak Sprint 1 agar `data_hash` seragam dan holdout tidak pernah tercampur.)*
   - **LOPO-CV tambahan:** Karena validasi tetap hanya `2` partisipan (`14` kondisi; 1 kondisi salah ≈ `7,1` poin akurasi), kami menambahkan **Leave-One-Participant-Out 6 lipatan** pada 6 partisipan non-uji (`P01–P06`) tanpa pernah menyentuh `P07–P08`.
4. **Metrik:** F1-makro & akurasi per klip (`mean ± std` dari **3 seed: `1, 2, 3`**), F1 per kelas, voting mayoritas `14` kondisi validasi, LOPO-CV 6 lipatan, serta `MAE = mean(|tebakan - acuan|)` pada `14` kondisi validasi di `data/acuan_hitungan.csv`.

---

## 3. Hasil (Fakta Terukur dari Berkas `results/` dan `purwarupa/`)

### 3.1 Komparasi Utama 3 Seed (`1, 2, 3`) & LOPO-CV 6 Non-Uji (`n_test = 0`)

| Model / Anggota | Jalur | Val Macro-F1 (3-Seed `mean ± std`) | Val Acc (3-Seed `mean ± std`) | Voting Kondisi (14) | **LOPO-CV 6 Non-Uji (`mean ± std`)** | Parameter / Simpul | Latensi CPU (ms) | Durasi Mean (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline Starter (MLP) | `baseline` | `0,8651 ± 0,0145` | `0,8631 ± 0,0152` | 13/14 (0,9286) | — | — | — | 0,3 |
| Pembanding Non-DL (RF) | `non-dl-rf` | `0,9883 ± 0,0115` | `0,9881 ± 0,0111` | 14/14 (1,0000) | `0,9639 ± 0,0494` | 3.240 simpul | 103,33 | 3,4 |
| **Vira (`122450129`)** | `cnn` | `0,9788 ± 0,0086` | `0,9792 ± 0,0084` | **14/14 (1,0000)** | **`0,9748 ± 0,0333`** *(**#1**)* | 45.636 | 3,35 *(ONNX `0,61`)* | 16,5 |
| **Arya (`123450063`)** | `rnn` | `0,9747 ± 0,0092` | `0,9762 ± 0,0084` | **14/14 (1,0000)** | `0,9610 ± 0,0365` | 37.572 | 21,66 | 39,6 |
| **Salsabila (`123450070`)** | `trf` | **`0,9849 ± 0,0043`** *(**#1 DL**)* | **`0,9851 ± 0,0042`** | **14/14 (1,0000)** | `0,9722 ± 0,0427` *(**#2**)* | 32.692 | 3,31 | 9,6 |
| **Monica (`123450073`)** | `ae` | `0,9786 ± 0,0047` | `0,9792 ± 0,0042` | **14/14 (1,0000)** | `0,9705 ± 0,0396` *(**#3**)* | **11.932** | **2,29** | 16,6 |

### 3.2 Rekap Ablation Wajib & Utama (`seed = 1`, lengkap di `reports/hasil_ablasi_sprint2.md`)

| Ablation | Pembanding Varian | Hasil Terukur (`val_macro_f1`) | Kesimpulan Singkat |
|---|---|---|---|
| **1. Sebelum vs Sesudah Koreksi (Wajib)** | `A0` (tanpa koreksi) → `A1` (`28–46 s`) | RF `0,1396→0,9726`; CNN `0,2149→0,9725`; RNN `0,2391→0,9805`; TRF `0,2567→0,9819`; AE `0,2688→0,9819` | `A0` setara acak (`~0,25`); koreksi L2 mengangkat seluruh jalur `+0,71` s.d. `+0,83`. |
| **2. Piksel vs Titik Pose (Utama)** | `P0` (piksel `12×9` + gerak) → `P1` (pose 36 fitur) | RF `0,6863→0,9726`; CNN `0,7927→0,9725`; RNN `0,8718→0,9805`; TRF `0,8411→0,9819` | Pose unggul `+0,11` s.d. `+0,29` F1, menghindari hafalan pakaian/latar, dan menjaga privasi. |
| **3. CNN (`#20` — Vira)** | `BatchNorm` (S1) → `GroupNorm+clamp` (S2) / `dil(1,1,1)` / `12 sudut` | `0,9359 → 0,9725` (seed 1; 3-seed `0,9788`); `dil(1,1,1)=0,9909`; `12 sudut=0,9816` | `GroupNorm + clamp(±10)` menyembuhkan `#47` dan menaikkan voting ke `14/14`. |
| **4. RNN (`#21` — Arya)** | `Bi-GRU+MeanMax` vs `h_last` / `Uni-GRU` / `12 sudut` | `MeanMax=0,9805` vs `h_last=0,9472`; `Uni-GRU=0,9909` (`9,93 ms`); `12 sudut=0,9896` | `MeanMax` mengungguli `h_last` (`+0,0333`); `Uni-GRU` setengah parameter & 2× lebih cepat. |
| **5. Transformer (`#22` — Salsabila)** | `Patch 1/5/10`, `SinPE` vs `NoPE`, `12 sudut` | `Patch=5+SinPE=0,9819` vs `NoPE=0,9639`; `Patch=1=1,0000`; `12 sudut=0,9725` | *Positional encoding* krusial (`+0,0180`); model kecil `32,7K` param stabil di data kecil. |
| **6. Autoencoder (`#23` — Monica)** | `BatchNorm` (S1) → `GroupNorm+w0,15+clamp` / `w=0` / `lat 8,24` | `0,9250 (MSE 12,56) → 0,9819 (MSE 0,81)`; `w=0 → MSE 1,11`; `lat=8/24 → 0,9831` | `GroupNorm+clamp` menaikkan F1 `+0,0569` dan memangkas MSE rekonstruksi 15,6×. |
| **7. Non-DL (`#24` — Salsabila)** | `RF` vs `cw=balanced` / `12 sudut` / `24 koord` / `RBF-SVM` | RF `0,9726` (`balanced=0,9831`, `koord=0,9896`, `sudut=0,9545`); `RBF-SVM` `0,8554–0,9223` (`4,4 ms`) | RF kuat di split tetap tapi lambat (`103 ms`) & LOPO kalah dari CNN/TRF/AE; SVM cepat tapi LOPO `0,9270`. |

### 3.3 Hasil Hitung Repetisi (`python -m src.tim.hitung_repetisi --acuan data/acuan_hitungan.csv`)

> **Status acuan (transparan):** `DRAF_AUDIT_KURVA_POSE_MENUNGGU_2_PENGHITUNG`. Nilai `acuan` saat ini berasal dari audit visual langsung pada kurva biomekanik 18 detik (`lembar_verifikasi_pose_14_kondisi.png`, **bukan** angka instruksi `10`), sambil menunggu pengisian kolom silang `penghitung_a` (Arya) & `penghitung_b` (Monica) untuk konfirmasi manusia dua penilai.

- **MAE Asumsi Naif ("10 kali", ditolak):** `5,643`
- **MAE `R0` (1 sendi tetap `-siku_dy` + ambang tetap):** `4,214`
- **MAE `R1` (sendi adaptif per kelas + median filter + deteksi tahanan):** **`1,143`** (`-72,9%` vs `R0`)

| No | Partisipan | Latihan | Tipe Gerak | Acuan (A / B) | Tebakan `R0` | \|Galat `R0`\| | Tebakan `R1` | \|Galat `R1`\| |
|---:|---|---|---|---|---:|---:|---:|---:|
| #1 | P06 | peregangan pergelangan | `tahan_bertahap` | 2,0 (-/-) | 1 | 1,0 | 3 | 1,0 |
| #2 | P06 | putar leher pelan | `siklus_berulang` | 8,0 (-/-) | 1 | 7,0 | 6 | 2,0 |
| #3 | P06 | putar leher pelan | `siklus_berulang` | 6,0 (-/-) | 0 | 6,0 | 6 | 0,0 |
| #4 | P06 | angkat kedua lengan | `tahan_isometrik` | 2,0 (-/-) | 2 | 0,0 | 1 | 1,0 |
| #5 | P06 | angkat kedua lengan | `tahan_isometrik` | 1,0 (-/-) | 0 | 1,0 | 1 | 0,0 |
| #6 | P06 | putar bahu | `siklus_berulang` | 9,0 (-/-) | 8 | 1,0 | 8 | 1,0 |
| #7 | P06 | putar bahu | `siklus_berulang` | 9,0 (-/-) | 8 | 1,0 | 8 | 1,0 |
| #41 | P05 | angkat kedua lengan | `tahan_isometrik` | 2,0 (-/-) | 0 | 2,0 | 1 | 1,0 |
| #42 | P05 | putar bahu | `siklus_berulang` | 11,0 (-/-) | 12 | 1,0 | 11 | 0,0 |
| #43 | P05 | angkat kedua lengan | `tahan_isometrik` | 1,0 (-/-) | 2 | 1,0 | 1 | 0,0 |
| #44 | P05 | putar bahu | `siklus_berulang` | 16,0 (-/-) | 15 | 1,0 | 15 | 1,0 |
| #45 | P05 | peregangan pergelangan | `siklus_berulang` | 18,0 (-/-) | 2 | 16,0 | 21 | 3,0 |
| #46 | P05 | peregangan pergelangan | `siklus_berulang` | 20,0 (-/-) | 2 | 18,0 | 25 | 5,0 |
| #47 | P05 | putar leher pelan | `siklus_berulang` | 6,0 (-/-) | 3 | 3,0 | 6 | 0,0 |

### 3.4 Diagnostik Matriks Kebingungan & Pasangan Kelas Sulit (`reports/analisis_kesalahan.md`)
Pada seed 3 terverifikasi (`112` klip validasi `P05–P06`):
- **Pasangan `peregangan pergelangan ↔ angkat kedua lengan`:** **`0` klip tertukar** pada seluruh 4 jalur DL dan RF (`F1 rata pasangan = 0,9800–0,9921`).
- **Pasangan `putar leher pelan ↔ putar bahu` (kasus `#47` Sprint 1):** **`0` klip tertukar** pada seluruh 4 jalur DL (`putar leher pelan F1 = 1,0000` di semua model DL!). Satu-satunya 1–2 klip tersisa yang salah terjadi antara `putar bahu` dan `peregangan pergelangan` (tetap `14/14` benar pada voting kondisi).

---

## 4. Analisis (Memisahkan Fakta dan Interpretasi/Dugaan)

1. **Mengapa CNN dan AE Sembuh Total di Sprint 2 (Fakta + Interpretasi):**
   - *Fakta:* Pada Kondisi `#47` (`P05`), z-score fitur jangkar `bahu_L_dx/bahu_R_dx` mencapai `171,76` (vs maks `4,69` di kondisi validasi lain). Mengganti `BatchNorm1d → GroupNorm` + `clamp(±10)` mengangkat F1 seed 1 CNN dari `0,9359 → 0,9725` (3-seed `0,9788`) dan AE dari `0,9250 → 0,9819` (`MSE 12,56 → 0,81`).
   - *Interpretasi:* `GroupNorm` menormalisasi per sampel sehingga tidak terdistorsi oleh pergeseran statistik populasi `P01–P04` ketika partisipan baru memiringkan bahu; *clamping* mencegah gradien dan aktivasi meledak tanpa menyentuh `data_hash`.
2. **Efek Pose (`P1`) vs Piksel (`P0`) dan Mengapa Patchify Transformer Tidak Gagal di Data Kecil:**
   - *Fakta:* Pada `P0` (piksel `12×9` + gerak), F1 turun drastis (`RF 0,6863`, `CNN 0,7927`, `TRF 0,8411`, `RNN 0,8718`), sedangkan pada `P1` (pose 33 titik) seluruhnya naik ke `0,97–0,98`.
   - *Interpretasi & Dugaan:* Pada fitur piksel mentah, perbedaan pakaian/hijab dan posisi berdiri antar-partisipan (seperti teramati pada `P03` di LOPO-CV) menjadi pengganggu (*confounder*). Berbeda dari ViT berbasis citra besar yang butuh ribuan foto dan kerap gagal di data kecil, `PatchTransformerKlasifikasi` bekerja pada `8` token pose berdimensi rendah (`32.692` param), sehingga tidak *overfit* dan bahkan menempati peringkat #1 DL di split tetap (`0,9849 ± 0,0043`) dan #2 di LOPO-CV (`0,9722 ± 0,0427`).
3. **Pelajaran Kritis dari LOPO-CV (`P03`) dan Variasi Gaya Gerak Repetisi:**
   - *Fakta:* Pada LOPO-CV, semua model meraih `0,96–1,00` pada `P01, P02, P04, P05, P06`, tetapi turun pada `P03` (`RF 0,8547`, `TRF 0,8801`, `AE 0,8851`, `CNN/RNN 0,9028`). Pada hitung repetisi, partisipan ternyata melakukan **tahanan isometrik** (`1–2` kali) untuk `angkat kedua lengan`, bukan `10` ayunan, serta osilasi cepat (`18–20` kali) untuk `peregangan pergelangan` pada `P05` vs tahanan bertahap (`2` kali) pada `P06`.
   - *Dugaan & Batas Acuan:* Dua penghitung manusia pun dapat berbeda `±1–3` hitungan pada ayunan pergelangan cepat (`#45`, `#46`) atau batas antara tahanan dan repetisi (`#1`, `#4`). Oleh karena itu, verifikasi silang dua anggota (`penghitung_a`, `penghitung_b`) dan pencatatan *inter-rater disagreement* wajib dilengkapi sebelum klaim final.

---

## 5. Rekomendasi (Purwarupa B-min & Batas Berlaku Data)

### Jalur Purwarupa B-min Terpilih (`#27`): **Hibrida `1D-CNN GroupNorm (ONNX)` + `Deteksi Puncak Sudut Pose (R1)`**
- **Alasan pemilihan berbasis data (bukan hanya metrik tunggal atau "lebih DL"):**
  1. **Generalisasi lintas-partisipan terbaik:** `1D-CNN GroupNorm (122450129)` meraih **peringkat #1 LOPO-CV 6 non-uji (`0,9748 ± 0,0333`)** dengan variansi terendah, mengalahkan `RF` (`0,9639 ± 0,0494`), `Transformer` (`0,9722`), `AE` (`0,9705`), dan `RNN` (`0,9610`), sekaligus meraih `0,9788 ± 0,0086` (3-seed) dan voting kondisi `14/14` (`100%`). *(Kandidat cadangan: `Patchify Transformer` untuk split tetap `0,9849` dan `AE` untuk memori ultra-kecil `11.932` param.)*
  2. **Ukuran & Latensi CPU sangat ringan:** Artefak `purwarupa/model_klasifikasi.onnx` hanya **`184,19 KB`** (`186,38 KB` termasuk `normalisasi.json`, ekuivalensi PyTorch vs ONNX **`100,0%`**, `max_diff = 1e-6`) dengan latensi CPU **`0,606 ms/klip`** (~**170× lebih cepat** dari `RandomForest 103,33 ms/klip`).
  3. **Hitung repetisi jujur & adaptif:** Klasifikasi CNN mengarahkan `src/tim/hitung_repetisi.py` (`R1`, **`~3,00 ms`** per sekuens 18 detik) memilih sendi/sudut tepat per latihan (`MAE 1,143` vs `R0 4,214`).
  4. **Privasi & *Bottleneck* Terukur:** Memakai pose 33 titik tanpa menyimpan citra wajah. *Bottleneck* CPU *end-to-end* terukur ada pada ekstraksi `MediaPipe PoseLandmarker Lite` (`~138,7 ms/frame` pada `640×480`), sehingga mode *live* laptop disarankan pada **`5 fps`** (bukan `10 fps` penuh).

### Batas Berlaku Data & Larangan Klaim Berlebih
- Data berasal dari **8 partisipan** (4 latih, 2 val, 2 uji holdout tersegel) pada **1 ruangan terang stabil** (`228–235 lux`, latar dinding putih polos, menghadap kamera depan).
- **Sistem ini BUKAN alat ukur klinis/fisioterapi atau penghitung olahraga tersertifikasi**, dan tidak boleh diklaim akurat di luar sudut kamera depan, pencahayaan rendah, oklusi meja tinggi, atau gaya gerak non-standar tanpa kalibrasi ulang dan validasi holdout akhir (`--final`) pasca-Sprint 2.

---

## 6. Pembagian Kerja (Sprint 2 — Selaras Kontrak Tim & Kartu `#20`–`#29`)

| Anggota | NIM | Jalur Model | Kartu Sprint 2 | Ablation Utama yang Dikerjakan | Bagian Laporan & Artefak Tanggung Jawab |
|---|---|---|---|---|---|
| **Vira Putri Maharani** | `122450129` | **CNN** (`TemporalCNN GroupNorm`) | `#20`, `#29` | `A0 vs A1`, `P0 vs P1`, `BatchNorm vs GroupNorm+clamp`, `dilation (1,2,4) vs (1,1,1)`, `12 sudut`, `LOPO-CV` | Ringkasan, Rekomendasi, `reports/tim.md`, `AI_LOG.md`, koordinasi Sprint Goal & Log Sprint 2 |
| **Arya Muda Siregar** | `123450063` | **RNN** (`BiGRUKlasifikasi`) | `#21`, `#27` | `A0 vs A1`, `P0 vs P1`, `Bi-GRU vs Uni-GRU`, `MeanMax vs h_last`, `12 sudut`, `LOPO-CV` | Jalur RNN, ekspor Purwarupa B-min (`purwarupa/model_klasifikasi.onnx`, `inferensi.py`), pengukuran KB/ms & 5 contoh validasi |
| **Salsabila Putri Maharani** | `123450070` | **Transformer** (`PatchTransformerKlasifikasi`) & **Non-DL** | `#22`, `#24`, `#26`, `#28` | `A0 vs A1`, `P0 vs P1`, `Patch 1/5/10`, `SinPE vs NoPE`, `RF vs RBF-SVM`, subset fitur & `class_weight`, `R0 vs R1` | Jalur Transformer, pembanding non-DL (`catatan_non_dl.md`), integrasi `run_all.py --seeds 1 2 3`, analisis kesalahan, `README.md` & draf Portofolio |
| **Monica Patricia Tanjung** | `123450073` | **Autoencoder** (`TemporalAEKlasifikasi`) | `#25`, `#23` | `A0 vs A1`, `BatchNorm vs GroupNorm+clamp`, bobot rekonstruksi `0/0,15/0,30`, `latent 8/12/24`, `LOPO-CV` | Protokol L2 (`src/protokol/data.py`, `mutu.py`, `PROTOKOL.md`), `pytest`, `data/acuan_hitungan.csv`, jalur AE & penyegelan holdout `P07–P08` |
