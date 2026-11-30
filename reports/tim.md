# Laporan Tim — Tim 7 (Ruang Cerdas 5 Volt)

**Kasus:** Penghitung Repetisi Peregangan Meja Kerja (*Desk Stretch Repetition Counter*)  
**Pembimbing:** Ahmad Luky Ramdani · **Pengelola Meja:** Pak Ardika  
**Repositori:** https://github.com/Viramhrani/capstone-dl-tim-7  

Satu dokumen bersama, enam bagian. Seluruh angka evaluasi pada bagian Hasil dan Analisis ditarik langsung dari `results/*/metrics.json`, `reports/hasil_komparasi.md`, dan `reports/analisis_kesalahan.md` hasil eksekusi satu perintah `python run_all.py --seeds 1`.

---

## 1. Ringkasan

Tim 7 mengembangkan sistem pemantau peregangan meja kerja berbasis urutan **pose 33 titik MediaPipe** yang diekstrak dari rekaman kamera **Meja 5 Volt (sesi primer asli 16 November 2026, `640×480 @ 10 fps`)** dan diringkas menjadi **36 fitur biomekanik sendi tubuh atas** tanpa menyimpan citra wajah partisipan.

Pada **Sprint 1**, tim mengunci tugas **`klasifikasi` 4 jenis latihan peregangan** (*angkat kedua lengan, peregangan pergelangan, putar bahu, putar leher pelan*) pada data primer asli 16 November dan secara sadar menunda tugas **hitung repetisi (`data/repetisi.csv`)** ke **Sprint 2**. Keputusan ini diambil karena (1) berkas lama `data/peregangan_meja.npz` bertanggal `1 November 2026` (15 hari sebelum sesi rekaman meja) sehingga tidak sah dipakai sebagai data primer, dan (2) sesuai `tim-07.pdf`, angka instruksi `10` tidak boleh dipakai mentah sebagai *ground truth* repetisi tanpa penghitungan visual ulang oleh dua anggota.

Kami membandingkan **empat keluarga Deep Learning** (`1D-CNN`, `Bi-GRU`, `Patchify Transformer`, `Conv1d Autoencoder`) terhadap **baseline starter dosen (MLP)** dan **pembanding domain non-DL (`RandomForest` 180 fitur biomekanik)** pada split independen per partisipan (`P01–P04` latih, `P05–P06` validasi, `P07–P08` uji holdout tersegel). Hasil utama (`seed = 1`, `data_hash = 6ba5043ae5c45b7be5631417843f7733`):
- Seluruh 4 model DL mengalahkan `baseline` starter (`val_macro_f1 = 0,8848`).
- Dua model DL teratas — **Transformer (`123450070`: `0,9819`, `3,06 ms/klip`)** dan **Bi-GRU (`123450063`: `0,9805`, `15,84 ms/klip`)** — mengungguli baik `baseline` maupun pembanding non-DL `RandomForest` (`0,9726`, `184,18 ms/klip`) dengan akurasi voting kondisi sempurna **`14/14` (`100%`)** dan latensi jauh di bawah batas *real-time* `100 ms/frame`.

---

## 2. Protokol

Protokol evaluasi tim ditulis lengkap di `src/protokol/PROTOKOL.md`, diimplementasikan di `src/protokol/data.py`, dan diverifikasi oleh `20` unit test (`python -m unittest discover -s tests -v`) serta `python -m src.protokol.periksa_data` (`LULUS`):

1. **Sumber Data Primer Asli (`16 November 2026`, `simulasi = false`):** Arsip komputer meja `tim07/sesi-20261116-155014` (`label.csv`, `64` kondisi, `8` partisipan × `4` latihan × `2` ulangan) berpasangan dengan arsip kamera `tim07/web-20261116-155020-4dc5` (`19.137` foto `.jpg @ 10 fps`).
2. **Representasi Pose Tanpa Wajah:** MediaPipe `PoseLandmarker` mengekstrak `33` titik pose yang diringkas menjadi `36` fitur biomekanik tubuh atas (koordinat hidung, telinga, bahu, siku, pergelangan, telunjuk, kelingking relatif pusat bahu dan ter-skala lebar bahu + `12` sudut sendi/orientasi kepala–bahu) ke `data/pose_sesi_16nov.npz` (`7,28 MB`, `0` NaN).
3. **Koreksi Geser Label (`~+28 detik`) & Pembersihan Ekor Blok:** Audit visual dan korelasi silang menemukan pergeseran sistematis `+27,5` s.d. `+28` detik antara `label.csv` dan kamera (`t_kamera ≈ t_label + 28 s`). Oleh karena itu, setiap kondisi dipotong pada jendela bersih **`28,0–46,0 detik`** (`180` frame = `18,0` detik). Delapan kondisi ekor blok (`posisi 8/8`: `#8, #16, #24, #32, #40, #48, #56, #64`) dibuang karena jatuh ke jeda pergantian partisipan (`#48` deteksi `76,9%`, `#56` `38,9%`) atau terpotong (`#64`). **Seluruh `56` kondisi tersisa (`posisi 0..6`) memiliki deteksi pose `100,0%`.**
4. **Segmentasi Klip Klasifikasi:** Jendela geser **`4,0 detik` (`40` frame)** dengan langkah **`2,0 detik` (`20` frame)** menghasilkan `8` klip per kondisi (`448` klip total berukuran `[40, 36]`). Ukuran ini sesuai panduan `tim-07.pdf` sekaligus memastikan `n_train = 224 ≥ 128` bagi `src/common/baseline.py` (yang tidak boleh diubah).
5. **Split Bebas Kebocoran per Partisipan & Normalisasi:**
   - **Latih:** `P01, P02, P03, P04` (`28` kondisi / `224` klip)
   - **Validasi:** `P05, P06` (`14` kondisi / `112` klip)
   - **Uji Holdout:** `P07, P08` (`14` kondisi / `112` klip — **tersegel di Sprint 1, `n_test = 0`**, hanya dievaluasi sekali oleh Penjaga Data di Sprint 2 lewat `--final`).
   - Normalisasi z-score per kanal fitur dihitung **hanya dari `X_train`**, lalu diterapkan apa adanya ke `X_val` dan `X_test`.
6. **Integritas, `data_hash`, dan Anggaran Komputasi:**
   - `src/common/` tidak diubah (`0` baris diff).
   - `data_hash` resmi (`seed split 2026`): **`6ba5043ae5c45b7be5631417843f7733`** (identik pada seluruh `6` berkas `results/*/metrics.json`).
   - Anggaran komputasi `≤ 20 menit` CPU laptop per run terpenuhi lega (durasi aktual `1,4–64,3 detik`).

---

## 3. Hasil

Tabel berikut dirakit langsung oleh `python run_all.py --seeds 1` pada split validasi `P05–P06` (`112` klip / `14` kondisi, `n_test = 0`, `data_hash = 6ba5043ae5c45b7be5631417843f7733`, perangkat `cpu laptop`):

| Model / Anggota | Jalur | Seed | Val Macro-F1 | Val Acc (112 klip) | Voting Kondisi (14) | Parameter / Simpul | Latensi (ms) | Durasi (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline Starter (MLP) | `baseline` | 1 | 0,8848 | 0,8839 | 14/14 (1,0000) | - | - | 1,4 |
| Pembanding Non-DL (RF) | `non-dl-rf` | 1 | 0,9726 | 0,9732 | 14/14 (1,0000) | 3.266 simpul | 184,18 | 4,4 |
| **Vira (`122450129`)** | `cnn` | 1 | **0,9359** | **0,9375** | 13/14 (0,9286) | 45.636 | 9,31 | 28,6 |
| **Arya (`123450063`)** | `rnn` | 1 | **0,9805** | **0,9821** | 14/14 (1,0000) | 37.572 | 15,84 | 64,3 |
| **Salsabila (`123450070`)** | `trf` | 1 | **0,9819** | **0,9821** | 14/14 (1,0000) | 32.692 | **3,06** | 21,1 |
| **Monica (`123450073`)** | `ae` | 1 | **0,9250** | **0,9286** | 13/14 (0,9286) | **11.932** | 14,29 | 45,2 |

### F1 Per Kelas Latihan dan Akurasi Per Partisipan Validasi

| Model / NIM | `angkat kedua lengan` | `peregangan pergelangan` | `putar bahu` | `putar leher pelan` | Acc `P05` (56 klip) | Acc `P06` (56 klip) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 0,8889 | 0,8750 | 0,8621 | 0,9130 | 0,8929 | 0,8750 |
| `pembanding_rf` | 0,9677 | 0,9583 | 0,9846 | 0,9796 | 0,9821 | 0,9643 |
| `122450129` (CNN) | 0,9846 | 0,9796 | 0,8955 | 0,8837 | 0,8929 | 0,9821 |
| `123450063` (RNN) | 1,0000 | 0,9583 | 0,9841 | 0,9796 | 0,9821 | 0,9821 |
| `123450070` (TRF) | 1,0000 | 0,9600 | 0,9677 | 1,0000 | 0,9643 | 1,0000 |
| `123450073` (AE) | 0,9841 | 0,9600 | 0,8986 | 0,8571 | 0,8750 | 0,9821 |

---

## 4. Analisis

1. **Mengapa Deep Learning Diperlukan dibanding Pembanding Non-DL?**
   - `baseline` MLP (`0,8848`) meratakan `[40, 36]` menjadi vektor `1.440` sehingga peka terhadap pergeseran fase gerakan di dalam klip 4 detik; akibatnya kelas periodik `putar bahu` (`F1 = 0,8621`) dan `peregangan pergelangan` (`F1 = 0,8750`) paling sering tertukar.
   - Pembanding non-DL `RandomForest` (`180` fitur statistik biomekanik, fitur terpenting `kelingking_L_rel_dy__mean`, `telunjuk_R/L_dy__mean`, `pergelangan_L/R_dy__mean`, `sudut_siku_L/R__mean`, `hidung_dx__iqr90_10`) mencapai `val_macro_f1 = 0,9726`, tetapi membutuhkan **`184,18 ms/klip`** (melewati anggaran *real-time* `100 ms/frame` pada kamera `10 fps`).
   - Sebaliknya, **Transformer (`3,06 ms/klip`, ~60× lebih cepat)** dan **RNN Bi-GRU (`15,84 ms/klip`, ~11× lebih cepat)** mengungguli akurasi `RandomForest` sekaligus sangat ringan untuk inferensi langsung di laptop meja.

2. **Analisis Kegagalan Nyata — Mengapa CNN dan AE Meleset pada Kondisi `#47` (`P05`)?**
   - Tabel per partisipan menunjukkan kesenjangan tajam pada `CNN` (`P05 = 0,8929` vs `P06 = 0,9821`) dan `AE` (`P05 = 0,8750` vs `P06 = 0,9821`). Confusion matrix di `reports/analisis_kesalahan.md` mengungkap bahwa **kedua model tersebut sama-sama salah hanya pada 1 kondisi yang persis sama**: **Kondisi `#47` (`P05`, `putar leher pelan` → diprediksi `putar bahu` pada `5/8` klip)**.
   - Investigasi statistik z-score fitur menemukan akar masalah fisiknya: pada data latih `P01–P04`, koordinat jangkar bahu ter-skala `bahu_L_dx` dan `bahu_R_dx` hampir konstan (`≈ ±0,5`, simpangan baku sangat kecil). Saat `P05` sedikit memutar/memiringkan bahu ketika menoleh di Kondisi `#47`, z-score kedua fitur tersebut melonjak hingga maksimum **`171,76`** (rata-rata absolut `17,89`; variansi fitur `#47 = 164,87` dibanding `P06 = 0,932`).
   - **Perbedaan mekanisme normalisasi antar-arsitektur menjelaskan hasilnya secara langsung:**
     - `CNN` dan `AE` menggunakan **`BatchNorm1d`** yang memakai statistik berjalan dari 4 partisipan latih (`P01–P04`), sehingga lonjakan z-score `171,76` langsung mendistorsi aktivasi fitur (sekaligus menyebabkan `val_recon_mse = 12,56` pada AE).
     - `RNN` (`LayerNorm` per langkah waktu) dan `Transformer` (`Pre-Norm LayerNorm` per token 5 frame) menormalisasi **per sampel**, sehingga lonjakan skala lintas-partisipan diredam otomatis dan keduanya mencapai **`14/14` (`100%`)** pada voting kondisi.

3. **Trade-off Ukuran Model vs Kapasitas:**
   - `Autoencoder` (`123450073`) adalah model paling ringkas (`11.932` parameter, ~`47 KB` FP32) karena memakai *bottleneck* laten `12` dimensi dan objektif ganda (klasifikasi + rekonstruksi `MSE` berbobot `0,3`), namun kapasitas kecil dan `BatchNorm1d` membuatnya paling rentan pada `#47`.
   - `Transformer` (`123450070`, `32.692` parameter) dan `Bi-GRU` (`123450063`, `37.572` parameter) memberikan keseimbangan terbaik antara akurasi, ketahanan lintas-partisipan, dan ukuran model.

---

## 5. Rekomendasi

### Kandidat Utama dari Sprint 1
- **Kandidat #1 (Utama untuk purwarupa *real-time*):** **Patchify Transformer (`123450070`)** — `val_macro_f1 = 0,9819`, voting kondisi `14/14`, parameter ramping (`32.692`), dan **latensi tercepat (`3,06 ms/klip`)**.
- **Kandidat #2 (Cadangan paling stabil antar-partisipan):** **Bi-GRU (`123450063`)** — `val_macro_f1 = 0,9805`, akurasi `P05` dan `P06` seimbang sempurna (`0,9821` dan `0,9821`), voting kondisi `14/14`, latensi `15,84 ms/klip`.

### Rencana Kerja Sprint 2 (Menuju Uji Purwarupa & Evaluasi Akhir)
1. **Penyelesaian Tugas Hitung Repetisi (`#6`):** Melengkapi penghitungan visual ulang `data/repetisi.csv` oleh dua anggota untuk 56 kondisi bersih 16 November sehingga sistem purwarupa dapat memprediksi **jenis latihan + jumlah repetisi** secara serempak (*multi-task* atau bertingkat) dengan pembanding non-DL `src/pembanding/puncak_sudut.py`.
2. **Perbaikan Ketahanan Lintas-Partisipan:** Menguji pemangkasan outlier z-score (*clipping* atau membuang koordinat jangkar `bahu_L_dx/bahu_R_dx` yang kuasi-konstan) serta mengganti `BatchNorm1d → GroupNorm/LayerNorm` pada jalur `CNN` dan `AE` sebagai eksperimen ablasi formal.
3. **Evaluasi Formal Sprint 2:** Menjalankan **3 seed (`1, 2, 3`)** untuk seluruh jalur (`rerata ± simpangan baku`), minimal **2 ablasi formal** per jalur, ekspor **ONNX** + pengukuran ukuran berkas (KB) dan latensi di laptop Meja 5 Volt, serta mengevaluasi data uji holdout `P07–P08` **sekali** (`--final`) oleh Penjaga Data & Evaluasi.
4. **Kepatuhan Privasi:** Seluruh laporan, repositori, dan video Demo tetap hanya menggunakan koordinat/kerangka pose tanpa pernah menampilkan wajah partisipan.

---

## 6. Pembagian Kerja

Pembagian jalur dan tugas sampingan di bawah ini **100% selaras dengan Kontrak Tim pada Workbench**:

| Anggota | NIM | Jalur Model | Tugas Sampingan | Bagian Laporan & Tanggung Jawab Utama |
|---|---|---|---|---|
| **Vira Putri Maharani** | `122450129` | **CNN** (`TemporalCNN` 1D Multi-Dilation) | Koordinator Tim | Ringkasan, Rekomendasi, integrasi PR tim, jalur CNN (`models/122450129/`) & uji simulasi (`#1, #2, #3, #12, #13`) |
| **Arya Muda Siregar** | `123450063` | **RNN** (`BiGRUKlasifikasi` 1-Layer Bi-GRU) | Reproduksi Demo | Gladi simulasi, jalur RNN (`models/123450063/`), persiapan hitung ulang repetisi Sprint 2 & rekaman Demo (`#6, #10, #11, #14, #15`) |
| **Salsabila Putri Maharani** | `123450070` | **Transformer** (`PatchTransformerKlasifikasi`) | Analis Utama & Integrator | Pembanding non-DL (`src/pembanding/`), `run_all.py`, analisis kesalahan & tabel komparasi (`#7, #8, #9, #16, #17`) |
| **Monica Patricia Tanjung** | `123450073` | **Autoencoder** (`TemporalAEKlasifikasi`) | Penjaga Data & Evaluasi | Protokol data primer 16 Nov (`src/protokol/`), `data/MANIFEST.json`, pemeriksaan mutu, jalur AE & penjaga holdout `P07–P08` (`#4, #5, #18, #19`) |

**Komponen yang tidak tersedia (bila ada):** Tidak ada. Seluruh 4 jalur model (CNN, RNN, Transformer, Autoencoder), pembanding non-DL, dan baseline starter terisi lengkap dan berjalan melalui `python run_all.py`.
