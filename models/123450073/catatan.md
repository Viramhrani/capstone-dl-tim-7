# Catatan Model Temporal Autoencoder (NIM: 123450073 — Monica Patricia Tanjung, Sprint 2 · `#23`)

## 1. Penyempurnaan Sprint 2 atas Temuan Sprint 1
Pada Sprint 1, `TemporalAEKlasifikasi` (`BatchNorm1d`, `recon_weight = 0,30`, `11.932` parameter) menjadi model paling ringan di tim, tetapi hanya meraih `val_macro_f1 = 0,9250` dengan lonjakan **`val_recon_mse = 12,5607`** akibat anomali z-score `bahu_L_dx/bahu_R_dx = 171,76` pada Kondisi `#47` (`P05`).

Penyempurnaan di Sprint 2 (`models/123450073/run.py`):
1. **Mengganti `BatchNorm1d` → `GroupNorm(4, C)`** pada kedua lapisan encoder `Conv1d` (`36 → 24 → 12`) agar ruang laten kebal terhadap pergeseran distribusi antar-partisipan.
2. **Menambahkan `torch.clamp(x, -10.0, 10.0)`** pada masukan dan target rekonstruksi bersih + menyetel bobot rekonstruksi ke **`0,15`** agar keseimbangan rekonstruksi dan klasifikasi optimal tanpa menambah satu pun parameter (`11.932` param tetap).
3. **Menyediakan sakelar ablation:** `--norm (group|batch)`, `--recon-weight`, `--latent (8|12|24)`, dan `--tanpa-koreksi` (`A0 vs A1`).

## 2. Tabel Ablation Sprint 2 (`seed = 1`, Holdout `P07–P08` Tersegel)

| Kelompok Ablation | Varian | `val_macro_f1` | `val_acc` | `val_recon_mse` | Parameter | Latensi PyTorch (ms) |
|---|---|---:|---:|---:|---:|---:|
| **A0 vs A1 (Wajib)** | `A0`: Sebelum koreksi geser (`lag=0`, tanpa buang ekor blok) | 0,2688 | 0,2679 | - | 11.932 | - |
| **A0 vs A1 (Wajib)** | **`A1`: Koreksi jendela `28–46 s` + buang ekor blok (baku)** | **0,9819** | **0,9821** | **0,8056** | 11.932 | 1,99 |
| **Normalisasi & Perbaikan `#47`** | Sprint 1: `BatchNorm1d` + `latent=12` + `w=0,30` tanpa clamp | 0,9250 | 0,9286 | 12,5607 | 11.932 | 2,29 |
| **Normalisasi & Perbaikan `#47`** | **Sprint 2 Final: `GroupNorm(4)` + `latent=12` + `w=0,15` + `clamp(±10)`** | **0,9819** | **0,9821** | **0,8056** | **11.932** | **1,99** |
| **Bobot Rekonstruksi** | `GroupNorm(4)` + `w = 0,00` (tanpa loss rekonstruksi) | 0,9818 | 0,9821 | 1,1065 | 11.932 | 2,34 |
| **Bobot Rekonstruksi** | `GroupNorm(4)` + `w = 0,30` (rekonstruksi lebih kuat) | 0,9819 | 0,9821 | 0,8009 | 11.932 | 2,28 |
| **Dimensi Bottleneck** | `GroupNorm(4)` + `latent = 8` | 0,9831 | 0,9821 | 0,7930 | 10.672 | 2,40 |
| **Dimensi Bottleneck** | `GroupNorm(4)` + `latent = 24` | 0,9831 | 0,9821 | 0,9546 | 15.712 | 1,89 |

**Kesimpulan satu kalimat per ablation:**
- **A0 vs A1:** Koreksi `28–46 s` menaikkan F1 Autoencoder dari acak (`0,2688`) menjadi `0,9819` (`+0,7131`).
- **BatchNorm vs GroupNorm+Clamp:** Perbaikan Sprint 2 menyembuhkan kegagalan `#47`, menaikkan F1 seed 1 sebesar **`+0,0569`** (`0,9250 → 0,9819`), dan menurunkan galat rekonstruksi MSE **15,6× lebih bersih** (`12,5607 → 0,8056`).
- **Bobot Rekonstruksi & Laten:** Mengaktifkan loss rekonstruksi (`w = 0,15–0,30`) menurunkan MSE rekonstruksi dari `1,1065` ke `0,80` (berguna sebagai diagnostik mutu pose) tanpa mengorbankan F1 klasifikasi, dan bottleneck `8–12` sudah sangat memadai (`~10,7K–11,9K` parameter).

## 3. Hasil Konfigurasi Akhir 3 Seed & LOPO-CV (`data_hash = 6ba5043ae5c45b7be5631417843f7733`, `n_test = 0`)

| Evaluasi | Rincian | Macro-F1 (`mean ± std`) | Acc (`mean ± std`) | Voting Kondisi |
|---|---|---:|---:|---:|
| **Split Tetap 3 Seed (`P05–P06`)** | Seed 1: `0,9819`, Seed 2: `0,9719`, Seed 3: `0,9819` | **`0,9786 ± 0,0047`** | **`0,9792 ± 0,0042`** | **`14/14` (`1,0000`)** |
| **LOPO-CV 6 Non-Uji (`P01–P06`)** | `P01=0,9844`, `P02=1,0000`, `P03=0,8851`, `P04=0,9692`, `P05=0,9844`, `P06=1,0000` | **`0,9705 ± 0,0396`** | — | — |

## 4. Reproduksi
```bash
python models/123450073/run.py --seed 1
python models/123450073/run.py --seed 2
python models/123450073/run.py --seed 3
python -m src.protokol.jalankan_ablasi_sprint2
```
