# Pemeriksaan Mutu Data Primer — Tim 7 (Ruang Cerdas 5 Volt)

**Berkas:** `data/peregangan_meja.npz`  
**SHA-256 berkas:** `302dfbd16c3b421cbf0a91d69b3173d2562c12b078e843f73f5cdba2df9967ef`  
**`data_hash` (tanpa split):** `20325504c591668522c584f767123bcb`  
**`data_hash` (split seed 2026):** `aeda5c2993d852ca51dea5162745d11c`  
**Kunci NPZ:** `X`, `y`, `y_kelas`, `partisipan`

## Struktur dan Kelengkapan

| Pemeriksaan | Hasil | Status |
|---|---|---|
| Bentuk tensor fitur | `(64, 200, 36)` (kondisi × frame × fitur) | OK |
| Target repetisi | `(64,)`, rentang 8.9–16.4, rata-rata 12.96 | OK |
| Label kelas | 4 kelas, masing-masing 16, 16, 16, 16 kondisi | OK |
| Partisipan | 8 partisipan, masing-masing 8, 8, 8, 8, 8, 8, 8, 8 kondisi | OK |
| Nilai hilang / tak hingga | tidak ada | OK |
| Fitur konstan | tidak ada (std minimum 0.0272) | OK |
| Duplikat sekuens persis | 0 | OK |
| Split P01–P05 / P06 / P07–P08 | 40 / 8 / 16 sekuens | OK |

## Sebaran per Partisipan

| Partisipan | Jumlah kondisi | Sebaran kelas (0/1/2/3) |
|---|---|---|
| P01 | 8 | 2/2/2/2 |
| P02 | 8 | 2/2/2/2 |
| P03 | 8 | 2/2/2/2 |
| P04 | 8 | 2/2/2/2 |
| P05 | 8 | 2/2/2/2 |
| P06 | 8 | 2/2/2/2 |
| P07 | 8 | 2/2/2/2 |
| P08 | 8 | 2/2/2/2 |

## Konsistensi Setelah Praproses Protokol

| Split | n | Rata-rata X (z-score latih) | Std X | Rata-rata y | Std y |
|---|---|---|---|---|---|
| Latih P01–P05 | 40 | 0.0000 | 1.0000 | 12.9600 | 2.2095 |
| Validasi P06 | 8 | -0.0945 | 1.2189 | 12.7000 | 2.2583 |
| Uji P07–P08 | 16 | -0.1625 | 1.2963 | 13.0875 | 2.2234 |

## Catatan

- Data primer yang diperiksa adalah data sesi meja 11 November 2026 yang sudah ada; tidak ada perekaman ulang.
- Protokol membuang 10 frame pertama (1 detik) dari setiap kondisi. Setelah trimming, tensor menjadi `(64, 190, 36)`.
- Normalisasi z-score dihitung hanya dari data latih. Validasi dan uji memakai mean/std latih yang sama, sehingga std validasi/uji di atas 1 bukan kebocoran data, melainkan pergeseran domain antar-partisipan yang wajar.
- Data uji P07–P08 tidak dipakai untuk pelatihan, pemilihan checkpoint, atau pemilihan hyperparameter pada Sprint 1.

**Status akhir:** LULUS.
