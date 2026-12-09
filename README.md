# Penghitung Repetisi Peregangan Meja Kerja — Tim 7 (`Ruang Gerak` · Ruang Cerdas 5 Volt)

**Mata Kuliah:** `SD25-30003` Deep Learning — Program Studi Sains Data, Institut Teknologi Sumatera (ITERA)  
**Pembimbing:** Ahmad Luky Ramdani · **Pengelola Meja:** Pak Ardika Satria  
**Repositori:** https://github.com/Viramhrani/capstone-dl-tim-7 · **Laporan Lengkap:** [reports/tim.md](reports/tim.md) · **Log AI:** [AI_LOG.md](AI_LOG.md)

![Ringkasan Evaluasi Sprint 2 Tim 7 — Pose 33 Titik MediaPipe Tanpa Wajah](reports/grafik_sprint2_ringkasan.png)

---

## 1. Judul Kasus & Pertanyaan yang Dijawab

**Kasus Tim 7:** *Penghitung Repetisi Peregangan Meja Kerja: Komparasi CNN, RNN, Transformer, dan Autoencoder.*  
Sistem ini menjawab dua pertanyaan operasional secara serentak dari kamera web meja kerja (`10 fps`) **tanpa menyimpan citra wajah partisipan**:
1. **Klasifikasi latihan:** Latihan peregangan mana yang sedang dilakukan dari 4 kelas (*angkat kedua lengan, peregangan pergelangan, putar bahu, putar leher pelan*)?
2. **Hitung repetisi:** Berapa jumlah repetisi nyata (atau tahanan isometrik) yang dilakukan partisipan pada jendela gerakan tersebut?

---

## 2. Data Meja & Protokol Evaluasi (`Status L2`)

- **Sumber data primer asli (`16 November 2026`, `simulasi = false`):** Arsip komputer meja `tim07/sesi-20261116-155014` (`label.csv`, `64` kondisi: `8` partisipan × `4` latihan × `2` ulangan) + arsip kamera web `tim07/web-20261116-155020-4dc5` (`19.137` citra `640×480 @ 10 fps`, ~`1,30 GB`). Citra mentah tidak di-commit ke GitHub demi privasi partisipan; yang dipakai pemodelan adalah ekstrak **pose 33 titik MediaPipe (`PoseLandmarker Lite`)** menjadi **36 fitur biomekanik tubuh atas** (`data/pose_sesi_16nov.npz`, `7,28 MB`).
- **Koreksi protokol (`L2` — terverifikasi independen via `python -m src.protokol.mutu`):** Audit korelasi fisik label–elevasi pergelangan membuktikan pergeseran sistematis `~+28 detik` (korelasi naik dari **`-0,0086`** di `A0` menjadi **`+0,7993`** di `A1`). Protokol baku mengambil jendela bersih **`28,0–46,0 detik`** (`180` frame) dan membuang `8` kondisi ekor blok (`pos 7`: `#8, #16, ..., #64`), menyisakan **`56` kondisi dengan deteksi pose `100,0%`**, dipotong menjadi **`448` klip `4,0 detik` (`40` frame, langkah `20`)**.
- **Pemisahan bebas kebocoran (per partisipan):** Latih `P01–P04` (`224` klip), Validasi `P05–P06` (`112` klip / `14` kondisi), Uji holdout **`P07–P08`** (`112` klip — **TERSEGEL selama Sprint 1 & Sprint 2, `n_test = 0`**). Normalisasi z-score dihitung hanya dari `X_train`.
- **`data_hash` protokol beku (`split:2026`):** `6ba5043ae5c45b7be5631417843f7733` (identik di seluruh 6 jalur; `src/common/` 0 baris diubah). Detail lengkap di [src/protokol/PROTOKOL.md](src/protokol/PROTOKOL.md).

---

## 3. Tabel Komparasi Tiga Seed (`1, 2, 3`) & LOPO-CV 6 Non-Uji

Seluruh angka di bawah dirakit otomatis oleh `python run_all.py --seeds 1 2 3` dan `python -m src.protokol.jalankan_ablasi_sprint2` (holdout `P07–P08` tidak disentuh):

| Model / Anggota | Jalur | Val Macro-F1 (3-Seed `mean ± std`) | Val Acc (3-Seed `mean ± std`) | Voting Kondisi (14) | LOPO-CV 6 Non-Uji (`mean ± std`) | Parameter / Simpul | Latensi CPU (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline Starter (MLP) | `baseline` | `0,8651 ± 0,0145` | `0,8631 ± 0,0152` | 13/14 (0,9286) | — | — | — |
| Pembanding Non-DL (RF) | `non-dl-rf` | `0,9883 ± 0,0115` | `0,9881 ± 0,0111` | 14/14 (1,0000) | `0,9639 ± 0,0494` | 3.240 simpul | 103,33 |
| **Vira (`122450129`)** | `cnn` | `0,9788 ± 0,0086` | `0,9792 ± 0,0084` | **14/14 (1,0000)** | **`0,9748 ± 0,0333`** | 45.636 | 3,35 *(ONNX `0,61`)* |
| **Arya (`123450063`)** | `rnn` | `0,9747 ± 0,0092` | `0,9762 ± 0,0084` | **14/14 (1,0000)** | `0,9610 ± 0,0365` | 37.572 | 21,66 |
| **Salsabila (`123450070`)** | `trf` | **`0,9849 ± 0,0043`** | **`0,9851 ± 0,0042`** | **14/14 (1,0000)** | `0,9722 ± 0,0427` | 32.692 | 3,31 |
| **Monica (`123450073`)** | `ae` | `0,9786 ± 0,0047` | `0,9792 ± 0,0042` | **14/14 (1,0000)** | `0,9705 ± 0,0396` | **11.932** | **2,29** |

**Temuan Ablation Kunci ([reports/hasil_ablasi_sprint2.md](reports/hasil_ablasi_sprint2.md)):**
- **Sebelum (`A0`) vs Sesudah Koreksi (`A1: 28–46 s`):** Semua jalur jatuh ke acak di `A0` (`0,14–0,27`) dan melonjak ke `0,97–0,98` di `A1` (`+0,71` s.d. `+0,83`).
- **Piksel (`P0`) vs Titik Pose (`P1`):** Fitur pose MediaPipe mengungguli piksel+gerak di semua jalur (`+0,11` s.d. `+0,29` F1) tanpa menyimpan wajah.
- **Perbaikan `#47` (`BatchNorm1d → GroupNorm + clamp(±10)`):** CNN naik dari `0,9359 → 0,9788` (3-seed) dan AE naik dari `0,9250 → 0,9786` (`val_recon_mse` turun 15,6× dari `12,56` ke `0,81`).
- **Hitung Repetisi (`R0` vs `R1`, [reports/hasil_hitung_repetisi.md](reports/hasil_hitung_repetisi.md)):** Pemilihan sendi/sudut adaptif per kelas (`R1`) menurunkan MAE pada 14 kondisi validasi dari `4,214` (`R0`) dan `5,643` (asumsi naif "10 kali") menjadi **`1,143`**.

---

## 4. Purwarupa B-min (`purwarupa/`)

- **Jalur terpilih (hibrida):** **`TemporalCNN GroupNorm (122450129)` diekspor ke ONNX** untuk klasifikasi 4 latihan + **`src/tim/hitung_repetisi.py` (`R1`)** untuk deteksi puncak repetisi berbasis sudut/sendi pose.
- **Alasan pemilihan:** Meraih **generalisasi lintas-partisipan #1 pada LOPO-CV (`0,9748 ± 0,0333`)**, `14/14` voting kondisi validasi, ukuran berkas sangat kecil, latensi CPU sub-milidetik (`~170×` lebih cepat daripada Random Forest), dan menjaga privasi tanpa citra wajah.
- **Ukuran & Latensi CPU Terukur (`purwarupa/ringkasan_bmin.json`):**
  - Ukuran artefak: **`184,19 KB`** (`purwarupa/model_klasifikasi.onnx`) + **`2,19 KB`** (`purwarupa/normalisasi.json`) = **`186,38 KB` total** (ekuivalensi PyTorch vs ONNX Runtime **`100,0%`**, `max_diff = 1e-6`).
  - Latensi inferensi ONNX (1 klip `[1, 40, 36]`): **`0,606 ms/klip`** · Hitung puncak `R1` (18 s): **`~3,00 ms`**.
  - *Bottleneck* CPU *end-to-end*: ekstraksi `MediaPipe PoseLandmarker Lite` memerlukan **`~138,7 ms/frame`** pada `640×480` (~`5,55 s` untuk 40 frame @ 10 fps sekuensial), sehingga inferensi *live* pada laptop disarankan berjalan pada **`5 fps`**.

### 5 Contoh Inferensi Validasi (`P05–P06`, Tanpa Wajah & Tanpa Menyentuh Holdout `P07–P08`)

Dihasilkan langsung oleh `python purwarupa/inferensi.py --kondisi 3 6 43 45 47`:

| Kondisi (Val) | Partisipan | Label Asli | Prediksi Kelas (ONNX) | Voting Klip | Kepercayaan | Hitungan `R1` | Acuan Audit Kurva* | Latensi Cls+Rep (ms) |
|---:|---|---|---|---|---:|---:|---:|---:|
| `#3` | `P06` | `putar leher pelan` | **`putar leher pelan`** | `8/8` | `0,9548` | **`6`** | `6` | `2,98` |
| `#6` | `P06` | `putar bahu` | **`putar bahu`** | `8/8` | `0,8472` | **`8`** | `9` | `1,53` |
| `#43` | `P05` | `angkat kedua lengan` | **`angkat kedua lengan`** | `8/8` | `0,8480` | **`1`** *(tahan)* | `1` | `6,11` |
| `#45` | `P05` | `peregangan pergelangan` | **`peregangan pergelangan`** | `6/8` | `0,6314` | **`21`** | `18` | `5,92` |
| `#47` | `P05` | `putar leher pelan` | **`putar leher pelan`** | `8/8` | `0,9297` | **`6`** | `6` | `6,75` |

*\*Acuan pada `data/acuan_hitungan.csv` berasal dari audit visual kurva biomekanik 18 detik (bukan instruksi 10) dengan kolom konfirmasi silang 2 penghitung manusia siap dilengkapi.*

---

## 5. Batas Berlaku Data

- Dataset terbatas pada `8` partisipan (`4` latih, `2` val, `2` holdout tersegel) dalam satu kondisi ruangan terang (`228–235 lux`), latar dinding putih polos, dan posisi kamera depan.
- Variasi gaya latihan antar-partisipan cukup lebar (mis. `angkat kedua lengan` cenderung tahanan isometrik `1–2` kali, sedangkan `peregangan pergelangan` bervariasi antara tahanan bertahap dan ayunan cepat `18–20` kali).
- Sistem ini merupakan **purwarupa akademik** dan **bukan alat medis/fisioterapi tersertifikasi**; evaluasi holdout `P07–P08` (`--final`) baru dilakukan sekali pada pengumpulan akhir pasca-Sprint 2.

---

## 6. Anggota Tim

| Anggota | NIM | Jalur Model | Tugas Sampingan |
|---|---|---|---|
| **Vira Putri Maharani** | `122450129` | **CNN** (`TemporalCNN GroupNorm`) | Koordinator Tim |
| **Arya Muda Siregar** | `123450063` | **RNN** (`BiGRUKlasifikasi`) | Reproduksi & Purwarupa B-min |
| **Salsabila Putri Maharani** | `123450070` | **Transformer** (`PatchTransformerKlasifikasi`) | Analis Utama & Integrator |
| **Monica Patricia Tanjung** | `123450073` | **Autoencoder** (`TemporalAEKlasifikasi`) | Penjaga Data & Evaluasi |

---

## 7. Cara Menjalankan Ulang (Dari Klon Bersih)

### 1. Siapkan Lingkungan Python (`Python 3.11`)

```bash
git clone https://github.com/Viramhrani/capstone-dl-tim-7.git
cd capstone-dl-tim-7
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Siapkan Data Primer 16 November di `data/` (Satu Kali)

Berkas arsip kamera mentah (`~1,3 GB`) dan `.npz` tidak di-commit ke GitHub demi privasi. Salin dua berkas yang terdaftar pada `data/MANIFEST.json` ke folder `data/`:
- `data/label_sesi_16nov.csv` (dari arsip `tim07/sesi-20261116-155014/label.csv`)
- `data/pose_sesi_16nov.npz` (ekstrak pose 33 titik tanpa wajah; atau ekstrak ulang baca-saja dari arsip kamera `tim07/web-20261116-155020-4dc5` dengan `python -m src.protokol.ekstrak_pose --sesi <folder-sesi> --web <folder-web> --out data/pose_sesi_16nov.npz`).

### 3. Jalankan Seluruh Verifikasi, 3-Seed, Analisis, Hitung Repetisi, & Purwarupa B-min

```bash
# 1. Uji mutu & uji geser independen (L2) -> reports/mutu-data.md
python -m src.protokol.mutu

# 2. Seluruh pengujian unit anti-kebocoran, A0/A1, LOPO, repetisi & ONNX (22 test)
python -m pytest -q

# 3. DoD A — Reproduksi penuh 3 seed seluruh 6 jalur -> reports/hasil_komparasi.md
python run_all.py --seeds 1 2 3

# 4. Analisis kesalahan & diagnostik pasangan kelas sulit -> reports/analisis_kesalahan.md
python -m src.protokol.analisis

# 5. Hitung repetisi berbasis sudut pose (Ablation R0 vs R1) -> reports/hasil_hitung_repetisi.md
python -m src.tim.hitung_repetisi --acuan data/acuan_hitungan.csv

# 6. (Opsional) Seluruh eksperimen ablation (A0/A1, P0/P1, arsitektur & LOPO-CV)
python -m src.protokol.jalankan_ablasi_sprint2

# 7. Inferensi Purwarupa B-min ONNX pada 5 contoh validasi (tanpa wajah & tanpa holdout)
python purwarupa/inferensi.py --kondisi 3 6 43 45 47
```

Lisensi: MIT.
