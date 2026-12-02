# Analisis Kesalahan Validasi (P05-P06) — Tim 7

- **Tugas:** `klasifikasi` (4 kelas latihan peregangan meja kerja)
- **`data_hash` protokol aktif:** `6ba5043ae5c45b7be5631417843f7733`
- **Cakupan evaluasi:** 112 klip validasi (14 kondisi) dari partisipan `P05, P06`.
- **Kepatuhan anti-kebocoran:** Data uji holdout `P07-P08` tidak digunakan pada analisis ini (`n_test = 0`).

## 1. Ringkasan Kinerja Tingkat Klip, Partisipan, dan Kondisi

| Model / NIM | Jalur | Val Macro-F1 | Val Acc (112 klip) | Acc P05 (56 klip) | Acc P06 (56 klip) | Voting Kondisi (14) |
|---|---|---:|---:|---:|---:|---:|
| `baseline` | `baseline` | 0.8848 | 0.8839 | 0.8929 | 0.8750 | 14/14 (1.0000) |
| `pembanding_rf` | `non-dl-rf` | 0.9726 | 0.9732 | 0.9821 | 0.9643 | 14/14 (1.0000) |
| `122450129` | `cnn` | 0.9359 | 0.9375 | 0.8929 | 0.9821 | 13/14 (0.9286) |
| `123450063` | `rnn` | 0.9805 | 0.9821 | 0.9821 | 0.9821 | 14/14 (1.0000) |
| `123450070` | `trf` | 0.9819 | 0.9821 | 0.9643 | 1.0000 | 14/14 (1.0000) |
| `123450073` | `ae` | 0.9250 | 0.9286 | 0.8750 | 0.9821 | 13/14 (0.9286) |

## 2. F1 Per Kelas Latihan (Validasi P05-P06)

| Model / NIM | angkat kedua lengan | peregangan pergelangan | putar bahu | putar leher pelan |
|---|---:|---:|---:|---:|
| `baseline` | 0.8889 | 0.8750 | 0.8621 | 0.9130 |
| `pembanding_rf` | 0.9677 | 0.9583 | 0.9846 | 0.9796 |
| `122450129` | 0.9846 | 0.9796 | 0.8955 | 0.8837 |
| `123450063` | 1.0000 | 0.9583 | 0.9841 | 0.9796 |
| `123450070` | 1.0000 | 0.9600 | 0.9677 | 1.0000 |
| `123450073` | 0.9841 | 0.9600 | 0.8986 | 0.8571 |

## 3. Confusion Matrix dan Kondisi Validasi yang Meleset

### `baseline` (`baseline`)

| Asli \ Prediksi | angkat_lengan | pergelangan | putar_bahu | putar_leher |
|---|---:|---:|---:|---:|
| angkat_lengan | 32 | 0 | 0 | 0 |
| pergelangan | 1 | 21 | 1 | 1 |
| putar_bahu | 4 | 3 | 25 | 0 |
| putar_leher | 3 | 0 | 0 | 21 |

- Voting kondisi (14/14): **tidak ada kondisi validasi yang salah diprediksi.**

### `pembanding_rf` (`non-dl-rf`)

| Asli \ Prediksi | angkat_lengan | pergelangan | putar_bahu | putar_leher |
|---|---:|---:|---:|---:|
| angkat_lengan | 30 | 1 | 1 | 0 |
| pergelangan | 0 | 23 | 0 | 1 |
| putar_bahu | 0 | 0 | 32 | 0 |
| putar_leher | 0 | 0 | 0 | 24 |

- Voting kondisi (14/14): **tidak ada kondisi validasi yang salah diprediksi.**

### `122450129` (`cnn`)

| Asli \ Prediksi | angkat_lengan | pergelangan | putar_bahu | putar_leher |
|---|---:|---:|---:|---:|
| angkat_lengan | 32 | 0 | 0 | 0 |
| pergelangan | 0 | 24 | 0 | 0 |
| putar_bahu | 1 | 1 | 30 | 0 |
| putar_leher | 0 | 0 | 5 | 19 |

- Kondisi validasi yang meleset pada voting mayoritas 8 klip:
  - Kondisi `#47` (`P05`): asli `putar leher pelan` → diprediksi `putar bahu` (klip benar `3/8`, suara prediksi `5/8`).

### `123450063` (`rnn`)

| Asli \ Prediksi | angkat_lengan | pergelangan | putar_bahu | putar_leher |
|---|---:|---:|---:|---:|
| angkat_lengan | 32 | 0 | 0 | 0 |
| pergelangan | 0 | 23 | 0 | 1 |
| putar_bahu | 0 | 1 | 31 | 0 |
| putar_leher | 0 | 0 | 0 | 24 |

- Voting kondisi (14/14): **tidak ada kondisi validasi yang salah diprediksi.**

### `123450070` (`trf`)

| Asli \ Prediksi | angkat_lengan | pergelangan | putar_bahu | putar_leher |
|---|---:|---:|---:|---:|
| angkat_lengan | 32 | 0 | 0 | 0 |
| pergelangan | 0 | 24 | 0 | 0 |
| putar_bahu | 0 | 2 | 30 | 0 |
| putar_leher | 0 | 0 | 0 | 24 |

- Voting kondisi (14/14): **tidak ada kondisi validasi yang salah diprediksi.**

### `123450073` (`ae`)

| Asli \ Prediksi | angkat_lengan | pergelangan | putar_bahu | putar_leher |
|---|---:|---:|---:|---:|
| angkat_lengan | 31 | 0 | 1 | 0 |
| pergelangan | 0 | 24 | 0 | 0 |
| putar_bahu | 0 | 1 | 31 | 0 |
| putar_leher | 0 | 1 | 5 | 18 |

- Kondisi validasi yang meleset pada voting mayoritas 8 klip:
  - Kondisi `#47` (`P05`): asli `putar leher pelan` → diprediksi `putar bahu` (klip benar `3/8`, suara prediksi `5/8`).
