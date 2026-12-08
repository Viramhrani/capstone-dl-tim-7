# Pemeriksaan Mutu Data Primer Asli 16 November 2026 — Tim 7 (Ruang Cerdas 5 Volt)

Dibangkitkan otomatis melalui `python -m src.protokol.periksa_data`.

- **Arsip sesi meja:** `tim07/sesi-20261116-155014` (`label_sesi_16nov.csv`, SHA-256: `8f1d976d3e844460ba4a549383621f4796ee873b43bb5075aa6c50ace5b2d53a`)
- **Arsip fitur pose:** `data/pose_sesi_16nov.npz` (SHA-256: `fc1f21b2e2596b181fc3deb860e5a91867d4b405eaa7ecb3f6882aaa02736156`)
- **`data_hash` (tanpa split):** `8dceba34f78d04f5957b754cda28f77e`
- **`data_hash` (split seed 2026):** `6ba5043ae5c45b7be5631417843f7733`
- **Tugas Sprint 1 (`TUGAS`):** `klasifikasi` (4 jenis latihan peregangan)

## 1. Kelengkapan dan Integritas Data

| Pemeriksaan | Hasil | Status |
|---|---|---|
| Baris kondisi di `label_sesi_16nov.csv` | 64 kondisi (8 partisipan × 4 latihan × 2 ulangan) | OK |
| Kondisi terekstrak pose di `pose_sesi_16nov.npz` | 63 kondisi (#64 terpotong kamera pada 31 frame) | OK |
| Kondisi bersih dipakai (`pos 0..6` tiap blok) | 56 kondisi (8 kondisi ekor blok `pos 7` dibuang) | OK |
| Deteksi pose MediaPipe 33 titik pada 56 kondisi pakai | Minimum `100.0%` (100,0% seluruh frame terdeteksi) | OK |
| Bentuk tensor klip (`[N, T, F]`) | Latih `(224, 40, 36)`, Validasi `(112, 40, 36)`, Uji `(112, 40, 36)` | OK |
| Nilai `NaN` / `Inf` | tidak ada | OK |
| Fitur konstan | tidak ada (std min `0.0302`) | OK |
| Bebas kebocoran partisipan antar-split | Latih `['P01', 'P02', 'P03', 'P04']` / Val `['P05', 'P06']` / Uji `['P07', 'P08']` | OK |
| Syarat ukuran batch baseline starter (`n_train >= 128`) | `224` klip latih | OK |

## 2. Alasan Kuantitatif Pembuangan 8 Kondisi Ekor Blok (`pos 7`)

Audit visual dan korelasi silang terhadap gerakan `angkat kedua lengan` menunjukkan pergeseran
waktu sistematis sekitar **`+27,5` s.d. `+28` detik** antara `label.csv` dan kamera web.
Akibatnya, kondisi terakhir (`pos 7`: `#8, #16, #24, #32, #40, #48, #56, #64`) jatuh ke jeda
ganti partisipan atau terpotong saat kamera berhenti, sedangkan 7 kondisi pertama tiap blok (`pos 0..6`)
seluruhnya terdeteksi `100,0%`:

| Posisi dalam Blok (`0..7`) | Jumlah Kondisi di NPZ | Deteksi Min (%) | Deteksi Rata-rata (%) | Visibility Atas Rata-rata | Keputusan |
|---:|---:|---:|---:|---:|---|
| 0 | 8 | 100.0% | 100.00% | 0.992 | **Pakai** |
| 1 | 8 | 100.0% | 100.00% | 0.988 | **Pakai** |
| 2 | 8 | 100.0% | 100.00% | 0.991 | **Pakai** |
| 3 | 8 | 100.0% | 100.00% | 0.993 | **Pakai** |
| 4 | 8 | 100.0% | 100.00% | 0.989 | **Pakai** |
| 5 | 8 | 100.0% | 100.00% | 0.994 | **Pakai** |
| 6 | 8 | 100.0% | 100.00% | 0.992 | **Pakai** |
| 7 | 7 | 38.9% | 86.82% | 0.954 | Buang (ekor blok / jeda ganti) |

## 3. Sebaran Kelas per Split (56 Kondisi → 448 Klip 4 Detik)

| Split | Partisipan | Jumlah Klip | angkat kedua lengan | peregangan pergelangan | putar bahu | putar leher pelan |
|---|---|---:|---:|---:|---:|---:|
| Latih | P01, P02, P03, P04 | 224 | 48 | 56 | 56 | 64 |
| Validasi | P05, P06 | 112 | 32 | 24 | 32 | 24 |
| Uji (Holdout) | P07, P08 | 112 | 32 | 32 | 24 | 24 |

## 4. Konsistensi Normalisasi Z-Score (Dihitung dari Latih Saja)

| Split | n Klip | Rata-rata X | Std X |
|---|---:|---:|---:|
| Latih (`P01–P04`) | 224 | 0.0000 | 1.0000 |
| Validasi (`P05–P06`) | 112 | -0.0224 | 3.5537 |
| Uji Holdout (`P07–P08`) | 112 | -0.0175 | 0.9178 |

## 5. Catatan Privasi & Batasan Sprint 1

- Citra wajah partisipan tidak dimasukkan ke repositori maupun laporan; seluruh pemodelan
  memakai koordinat/sudut pose 33 titik MediaPipe (`data/pose_sesi_16nov.npz`).
- Data uji `P07–P08` tidak dipakai untuk pelatihan, pemilihan checkpoint, atau tuning pada Sprint 1.
- Tugas hitung repetisi ditunda ke Sprint 2 setelah hitungan manual (`data/repetisi.csv`) terverifikasi.

**Status akhir:** LULUS.

---

## 6. Uji Geser Independen Sprint 2 — Sebelum (`A0`) vs Sesudah Koreksi (`A1: 28,0–46,0 s`)

Uji ini mengukur kesesuaian fisik antara label `angkat kedua lengan` dengan sinyal elevasi
pergelangan tangan (`-0,5 × (pergelangan_L_dy + pergelangan_R_dy)`) pada **6 partisipan non-uji
(`P01–P06`)** tanpa memakai F1 model akhir (menghindari pemilihan geser yang melingkar) dan
tanpa menyentuh holdout `P07–P08`:

| Mode Protokol | Sumber A0/A1 | Klip Non-Uji | Elevasi `angkat lengan` | Elevasi Kelas Lain | Cohen's `d` | Korelasi Label–Elevasi |
|---|---|---:|---:|---:|---:|---:|
| **A0 (Sebelum koreksi)** | `A0_tanpa_koreksi_rekonstruksi_geser_blok` | 376 | 0.0486 | 0.0624 | -0.0192 | **-0.0086** |
| **A1 (Koreksi 28–46 s, baku)** | `A1_koreksi_28_46s_buang_ekor_blok` | 336 | 1.3572 | -0.3228 | 1.8767 | **0.7993** |

- **Kesimpulan uji geser:** Korelasi fisik label–elevasi melonjak dari `-0.0086` (hampir acak/negatif di `A0`) menjadi **`0.7993`** (`Cohen's d = 1.8767`) di `A1`. Ini membuktikan secara objektif (status tim **L2**) bahwa koreksi geser `28,0–46,0 s` wajib dipertahankan.

## 7. Diagnostik Anomali Lintas-Partisipan (`Kondisi #47`, `P05`)

- Maksimum `|z-score|` fitur jangkar bahu (`bahu_L_dx`, `bahu_R_dx`) pada Kondisi `#47`: **`171.76`** (dibanding maksimum kondisi validasi lainnya: `4.69`).
- Temuan ini menjadi dasar ilmiah penyempurnaan Sprint 2: penggantian `BatchNorm1d → GroupNorm` dan/atau pemangkasan outlier z-score (*clipping*) pada jalur `CNN` dan `AE`.

**Status akhir uji mutu + uji geser Sprint 2:** LULUS (`data_hash = 6ba5043ae5c45b7be5631417843f7733`).
