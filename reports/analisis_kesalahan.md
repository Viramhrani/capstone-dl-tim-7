# Analisis Kesalahan Validasi (P05-P06) — Tim 7

- **Tugas:** `klasifikasi` (4 kelas latihan peregangan meja kerja)
- **`data_hash` protokol aktif:** `6ba5043ae5c45b7be5631417843f7733`
- **Cakupan evaluasi:** 112 klip validasi (14 kondisi) dari partisipan `P05, P06`.
- **Kepatuhan anti-kebocoran:** Data uji holdout `P07-P08` tidak digunakan pada analisis ini (`n_test = 0`).

## 1. Ringkasan Kinerja Tingkat Klip, Partisipan, dan Kondisi

| Model / NIM | Jalur | Val Macro-F1 | Val Acc (112 klip) | Acc P05 (56 klip) | Acc P06 (56 klip) | Voting Kondisi (14) |
|---|---|---:|---:|---:|---:|---:|
| `baseline` | `baseline` | 0.8601 | 0.8571 | 0.9107 | 0.8036 | 13/14 (0.9286) |
| `pembanding_rf` | `non-dl-rf` | 0.9922 | 0.9911 | 0.9821 | 1.0000 | 14/14 (1.0000) |
| `122450129` | `cnn` | 0.9909 | 0.9911 | 0.9821 | 1.0000 | 14/14 (1.0000) |
| `123450063` | `rnn` | 0.9819 | 0.9821 | 0.9821 | 0.9821 | 14/14 (1.0000) |
| `123450070` | `trf` | 0.9909 | 0.9911 | 0.9821 | 1.0000 | 14/14 (1.0000) |
| `123450073` | `ae` | 0.9819 | 0.9821 | 0.9821 | 0.9821 | 14/14 (1.0000) |

## 2. F1 Per Kelas Latihan (Validasi P05-P06)

| Model / NIM | angkat kedua lengan | peregangan pergelangan | putar bahu | putar leher pelan |
|---|---:|---:|---:|---:|
| `baseline` | 0.8533 | 0.8936 | 0.8000 | 0.8936 |
| `pembanding_rf` | 0.9841 | 1.0000 | 0.9846 | 1.0000 |
| `122450129` | 1.0000 | 0.9796 | 0.9841 | 1.0000 |
| `123450063` | 1.0000 | 0.9600 | 0.9677 | 1.0000 |
| `123450070` | 1.0000 | 0.9796 | 0.9841 | 1.0000 |
| `123450073` | 1.0000 | 0.9600 | 0.9677 | 1.0000 |

## 3. Confusion Matrix dan Kondisi Validasi yang Meleset

### `baseline` (`baseline`)

| Asli \ Prediksi | angkat_lengan | pergelangan | putar_bahu | putar_leher |
|---|---:|---:|---:|---:|
| angkat_lengan | 32 | 0 | 0 | 0 |
| pergelangan | 1 | 21 | 0 | 2 |
| putar_bahu | 8 | 2 | 22 | 0 |
| putar_leher | 2 | 0 | 1 | 21 |

- Kondisi validasi yang meleset pada voting mayoritas 8 klip:
  - Kondisi `#7` (`P06`): asli `putar bahu` → diprediksi `angkat kedua lengan` (klip benar `0/8`, suara prediksi `7/8`).

### `pembanding_rf` (`non-dl-rf`)

| Asli \ Prediksi | angkat_lengan | pergelangan | putar_bahu | putar_leher |
|---|---:|---:|---:|---:|
| angkat_lengan | 31 | 0 | 1 | 0 |
| pergelangan | 0 | 24 | 0 | 0 |
| putar_bahu | 0 | 0 | 32 | 0 |
| putar_leher | 0 | 0 | 0 | 24 |

- Voting kondisi (14/14): **tidak ada kondisi validasi yang salah diprediksi.**

### `122450129` (`cnn`)

| Asli \ Prediksi | angkat_lengan | pergelangan | putar_bahu | putar_leher |
|---|---:|---:|---:|---:|
| angkat_lengan | 32 | 0 | 0 | 0 |
| pergelangan | 0 | 24 | 0 | 0 |
| putar_bahu | 0 | 1 | 31 | 0 |
| putar_leher | 0 | 0 | 0 | 24 |

- Voting kondisi (14/14): **tidak ada kondisi validasi yang salah diprediksi.**

### `123450063` (`rnn`)

| Asli \ Prediksi | angkat_lengan | pergelangan | putar_bahu | putar_leher |
|---|---:|---:|---:|---:|
| angkat_lengan | 32 | 0 | 0 | 0 |
| pergelangan | 0 | 24 | 0 | 0 |
| putar_bahu | 0 | 2 | 30 | 0 |
| putar_leher | 0 | 0 | 0 | 24 |

- Voting kondisi (14/14): **tidak ada kondisi validasi yang salah diprediksi.**

### `123450070` (`trf`)

| Asli \ Prediksi | angkat_lengan | pergelangan | putar_bahu | putar_leher |
|---|---:|---:|---:|---:|
| angkat_lengan | 32 | 0 | 0 | 0 |
| pergelangan | 0 | 24 | 0 | 0 |
| putar_bahu | 0 | 1 | 31 | 0 |
| putar_leher | 0 | 0 | 0 | 24 |

- Voting kondisi (14/14): **tidak ada kondisi validasi yang salah diprediksi.**

### `123450073` (`ae`)

| Asli \ Prediksi | angkat_lengan | pergelangan | putar_bahu | putar_leher |
|---|---:|---:|---:|---:|
| angkat_lengan | 32 | 0 | 0 | 0 |
| pergelangan | 0 | 24 | 0 | 0 |
| putar_bahu | 0 | 2 | 30 | 0 |
| putar_leher | 0 | 0 | 0 | 24 |

- Voting kondisi (14/14): **tidak ada kondisi validasi yang salah diprediksi.**

## 4. Diagnostik Pasangan Kelas Sulit (Sprint 2)

| Model / NIM | Pasangan `pergelangan` ↔ `angkat lengan` (Tertukar / F1 Rata) | Pasangan `putar leher` ↔ `putar bahu` (Tertukar / F1 Rata) |
|---|---:|---:|
| `baseline` | 1 klip / `0.8735` | 1 klip / `0.8468` |
| `pembanding_rf` | 0 klip / `0.9921` | 0 klip / `0.9923` |
| `122450129` | 0 klip / `0.9898` | 0 klip / `0.9921` |
| `123450063` | 0 klip / `0.9800` | 0 klip / `0.9839` |
| `123450070` | 0 klip / `0.9898` | 0 klip / `0.9921` |
| `123450073` | 0 klip / `0.9800` | 0 klip / `0.9839` |
