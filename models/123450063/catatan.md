# Catatan Model Bidirectional GRU (NIM: 123450063 — Arya Muda Siregar, Sprint 2 · `#21`)

## 1. Penyempurnaan Sprint 2
Pada Sprint 1, `BiGRUKlasifikasi` (`1-layer Bi-GRU 48/arah + LayerNorm(96) + MeanMax pooling`, `37.572` parameter) sudah tahan terhadap lonjakan z-score `#47` berkat `LayerNorm(96)` (`val_macro_f1 = 0,9805`, `14/14`).

Penyempurnaan di Sprint 2 (`models/123450063/run.py`):
1. Menambahkan pemangkasan outlier ringan `torch.clamp(x, -10.0, 10.0)` di masukan untuk menjaga kestabilan gradien rekuren lintas seed dan lintas partisipan (LOPO-CV).
2. Menambahkan sakelar ablation `--arah (bi|uni)`, `--pooling (meanmax|last)`, `--fitur (semua|sudut)`, dan `--tanpa-koreksi` (`A0 vs A1`).
3. Menjalankan evaluasi formal 3 seed (`1, 2, 3`) dan validasi silang `LOPO-CV` 6 partisipan non-uji (`P01–P06`).

## 2. Tabel Ablation Sprint 2 (`seed = 1`, Holdout `P07–P08` Tersegel)

| Kelompok Ablation | Varian | `val_macro_f1` | `val_acc` | Parameter | Latensi PyTorch (ms) |
|---|---|---:|---:|---:|---:|
| **A0 vs A1 (Wajib)** | `A0`: Sebelum koreksi geser (`lag=0`, tanpa buang ekor blok) | 0,2391 | 0,2321 | 37.572 | - |
| **A0 vs A1 (Wajib)** | **`A1`: Koreksi jendela `28–46 s` + buang ekor blok (baku)** | **0,9805** | **0,9821** | 37.572 | 17,16 |
| **P0 vs P1 (Utama)** | `P0`: Piksel `12×9` + beda gerak (`216` fitur @ `2 fps`) | 0,8718 | 0,8750 | 112.900 | - |
| **P0 vs P1 (Utama)** | **`P1`: Pose 33 titik MediaPipe (`36` fitur biomekanik)** | **0,9805** | **0,9821** | 37.572 | 17,16 |
| **Arah & Pooling** | **Sprint 2 Final: `Bi-GRU` + `MeanMax` + `clamp(±10)`** | **0,9805** | **0,9821** | 37.572 | 17,16–21,66 |
| **Arah & Pooling** | Sprint 1: `Bi-GRU` + `MeanMax` tanpa clamp | 0,9805 | 0,9821 | 37.572 | 17,88 |
| **Arah & Pooling** | `Unidirectional GRU` + `MeanMax` + `clamp(±10)` | 0,9909 | 0,9911 | 18.948 | 9,93 |
| **Arah & Pooling** | `Bi-GRU` + `h_last` pooling | 0,9472 | 0,9464 | 31.428 | 18,22 |
| **Fitur Sudut** | `Bi-GRU` + `12` fitur sudut pose saja | 0,9896 | 0,9911 | 30.660 | 15,05 |

**Kesimpulan satu kalimat per ablation:**
- **A0 vs A1:** Tanpa koreksi `28–46 s`, Bi-GRU jatuh ke acak (`0,2391`), sedangkan dengan protokol L2 melonjak ke `0,9805` (`+0,7414`).
- **P0 vs P1:** Urutan titik pose MediaPipe jauh lebih cocok untuk RNN daripada piksel (`0,9805` vs `0,8718`, `+0,1087`) dengan parameter 3× lebih sedikit.
- **Pooling (`MeanMax` vs `h_last`):** Mengganti `MeanMax` dengan `h_last` menurunkan F1 sebesar `-0,0333` (`0,9805 → 0,9472`), membuktikan pooling seluruh rentang 4 detik wajib untuk mencegah ketergantungan pada fase frame akhir.
- **Arah & Sudut:** `Uni-GRU` (`18.948` param, `9,93 ms`) dan masukan 12 sudut pose (`0,9896`) sama-sama kompetitif dan jauh lebih ringan pada CPU.

## 3. Hasil Konfigurasi Akhir 3 Seed & LOPO-CV (`data_hash = 6ba5043ae5c45b7be5631417843f7733`, `n_test = 0`)

| Evaluasi | Rincian | Macro-F1 (`mean ± std`) | Acc (`mean ± std`) | Voting Kondisi |
|---|---|---:|---:|---:|
| **Split Tetap 3 Seed (`P05–P06`)** | Seed 1: `0,9805`, Seed 2: `0,9618`, Seed 3: `0,9819` | **`0,9747 ± 0,0092`** | **`0,9762 ± 0,0084`** | **`14/14` (`1,0000`)** |
| **LOPO-CV 6 Non-Uji (`P01–P06`)** | `P01=0,9844`, `P02=1,0000`, `P03=0,9028`, `P04=0,9188`, `P05=0,9844`, `P06=0,9758` | **`0,9610 ± 0,0365`** | — | — |

## 4. Reproduksi
```bash
python models/123450063/run.py --seed 1
python models/123450063/run.py --seed 2
python models/123450063/run.py --seed 3
python -m src.protokol.jalankan_ablasi_sprint2
```
