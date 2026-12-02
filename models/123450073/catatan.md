# Catatan Model Temporal Autoencoder (NIM: 123450073 — Monica Patricia Tanjung)

## Arsitektur Model (`TemporalAEKlasifikasi`)
- **Jalur:** Autoencoder (Conv1d Denoising Representation Learning + Kepala Klasifikasi)
- **Masukan:** Klip pose 33 titik MediaPipe ter-ringkas `[N, 40, 36]` (`4,0` detik @ `10 fps`) dari sesi primer asli 16 Nov 2026.
- **Struktur:**
  1. **Encoder:** `Conv1d(36 → 24, k=5, s=2, p=2) + BatchNorm1d + ReLU` → `Conv1d(24 → 12, k=5, s=2, p=2) + BatchNorm1d + ReLU`, memampatkan klip menjadi ruang laten `[B, 12, 10]`.
  2. **Decoder (rekonstruksi *denoising*):** `ConvTranspose1d(12 → 24, k=4, s=2, p=1) + ReLU` → `ConvTranspose1d(24 → 36, k=4, s=2, p=1)` merekonstruksi klip bersih `x_clean` dari masukan teraugmentasi `xb`.
  3. **Kepala Klasifikasi:** `concat(z.mean(dim=2), z.max(dim=2))` (`24` fitur laten) → `Linear(24 → 48) → ReLU → Dropout(0,25) → Linear(48 → 4)`.
- **Jumlah parameter:** **`11.932`** (`~47 KB` FP32 — **paling ringan di Tim 7!**) · **Latensi inferensi CPU:** **`14,29 ms/klip`**.

## Alasan Optimizer, Joint Loss, dan Early Stopping
- **Optimizer:** `AdamW(lr=1,5e-3, weight_decay=1e-3)` + `CosineAnnealingLR(T_max=120)` + `clip_grad_norm_(2,0)`, `batch_size=32`.
- **Joint Loss:** `CrossEntropyLoss(label_smoothing=0,05) + 0,30 × MSE(recon, x_clean)`. Bobot `0,30` memaksa ruang laten 12 dimensi merangkum dinamika pose yang dapat direkonstruksi sekaligus diskriminatif bagi 4 jenis latihan.
- **Early stopping:** maksimum `120` epoch, `patience=25`, checkpoint terbaik (`best_epoch = 6`) dipilih dari `val_macro_f1` pada `P05–P06`; data uji `P07–P08` tersegel (`n_test = 0`).

## Hasil Sprint 1 (`seed = 1`, `data_hash = 6ba5043ae5c45b7be5631417843f7733`)
| Pembanding | `val_macro_f1` | `val_acc` | Voting Kondisi (14) | Parameter | Latensi (ms) |
|---|---:|---:|---:|---:|---:|
| **Temporal AE (`123450073`)** | **0,9250** | **0,9286** | 13/14 (0,9286) | **11.932** | **14,29** |
| Baseline Starter (MLP) | 0,8848 | 0,8839 | 14/14 (1,0000) | - | - |
| Pembanding Non-DL (RF 180 fitur) | 0,9726 | 0,9732 | 14/14 (1,0000) | 3.266 simpul | 184,18 |

- **Analisis kesalahan & diagnostik `val_recon_mse = 12,5607`:** Akurasi pada `P06` mencapai **`0,9821`** (`55/56` klip), namun turun pada `P05` (`0,8750`) akibat **Kondisi `#47` (`putar leher pelan` → `putar bahu`, `5/8` klip)**. Di `#47`, fitur jangkar `bahu_L_dx/bahu_R_dx` melonjak hingga z-score `171,76` sehingga error rekonstruksi MSE melonjak (`12,56`) dan `BatchNorm1d` terdistorsi — menariknya, tingginya skor rekonstruksi AE justru berfungsi sebagai **detektor anomali pergeseran pose**!
- **Rencana ablasi Sprint 2:** (1) bobot rekonstruksi `0,0` vs `0,1` vs `0,3`, (2) dimensi laten `8` vs `12` vs `24` + penggantian `BatchNorm1d → GroupNorm/LayerNorm`, (3) 3 seed (`1, 2, 3`), ONNX, dan evaluasi akhir holdout `P07–P08` sekali (`--final`).

## Reproduksi
```bash
python models/123450073/run.py --seed 1
```
Keluaran: `results/123450073/metrics.json`, `pred_val.npy`, dan `training_log.json`.
