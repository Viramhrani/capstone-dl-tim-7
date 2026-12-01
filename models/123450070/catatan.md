# Catatan Model Patchify Transformer (NIM: 123450070 — Salsabila Putri Maharani)

## Arsitektur Model (`PatchTransformerKlasifikasi`)
- **Jalur:** Transformer (Patchify Pre-Norm Self-Attention — Modul 09)
- **Masukan:** Klip pose 33 titik MediaPipe ter-ringkas `[N, 40, 36]` (`4,0` detik @ `10 fps`) dari sesi primer asli 16 Nov 2026.
- **Struktur:**
  1. **Patchify 5 frame (`0,5` detik/token):** mengubah `[B, 40, 36]` menjadi **`8` token** berukuran `180` (`5 × 36`). Kompleksitas matriks attention turun drastis dari `40×40 = 1.600` menjadi `8×8 = 64` sel.
  2. **Proyeksi & Posisi:** `Linear(180 → 48) + LayerNorm(48)` + Sinusoidal Positional Encoding.
  3. **Encoder:** `1` lapis `Pre-Norm TransformerEncoderLayer(d_model=48, nhead=4, dim_feedforward=96, dropout=0,15, activation="gelu", norm_first=True)` (`enable_nested_tensor=False`).
  4. **Pooling & Kepala Klasifikasi:** `LayerNorm(48)` → `concat(mean, max)` (`96`) → `Linear(96 → 48) → GELU → Dropout(0,25) → Linear(48 → 4)`.
- **Jumlah parameter:** **`32.692`** (`~128 KB` FP32) · **Latensi inferensi CPU:** **`3,06 ms/klip`** (tercepat di Tim 7!).

## Alasan Optimizer, Loss, dan Early Stopping
- **Optimizer:** `AdamW(lr=1e-3, weight_decay=1e-3)` + `CosineAnnealingLR(T_max=120)` + `clip_grad_norm_(2,0)`, `batch_size=32`.
- **Loss:** `CrossEntropyLoss(label_smoothing=0,05)`.
- **Early stopping:** maksimum `120` epoch, `patience=25`, checkpoint terbaik (`best_epoch = 6`) dipilih berdasarkan `val_macro_f1` pada `P05–P06`; data uji `P07–P08` tersegel (`n_test = 0`).

## Regularisasi & Augmentasi
- `Pre-Norm LayerNorm`, `attention/FFN dropout=0,15`, `head dropout=0,25`, `weight_decay=1e-3`, `label_smoothing=0,05`.
- Augmentasi batch latih: geser waktu `±3` frame, skala `0,90–1,10`, derau Gaussian `0,03`, *channel dropout* `5%`.

## Hasil Sprint 1 (`seed = 1`, `data_hash = 6ba5043ae5c45b7be5631417843f7733`)
| Pembanding | `val_macro_f1` | `val_acc` | Voting Kondisi (14) | Latensi (ms) |
|---|---:|---:|---:|---:|
| **Patchify Transformer (`123450070`)** | **0,9819** | **0,9821** | **14/14 (1,0000)** | **3,06** |
| Baseline Starter (MLP) | 0,8848 | 0,8839 | 14/14 (1,0000) | - |
| Pembanding Non-DL (RF 180 fitur) | 0,9726 | 0,9732 | 14/14 (1,0000) | 184,18 |

- **Peringkat #1 tim pada akurasi sekaligus latensi:** `F1 = 1,0000` pada `angkat kedua lengan` dan `putar leher pelan`, `1,0000` akurasi pada `P06` (`56/56` klip), `0,9643` pada `P05` (`54/56` klip), dan **`14/14` (`100%`)** voting kondisi — hanya `2` klip `putar bahu` yang sempat diprediksi `peregangan pergelangan`.
- **Rencana ablasi Sprint 2:** (1) ukuran patch `5` vs `1` (tanpa patch) vs `10` frame, (2) dengan vs tanpa *positional encoding*, (3) 3 seed (`1, 2, 3`) dan ekspor ONNX untuk purwarupa Meja 5 Volt.

## Reproduksi
```bash
python models/123450070/run.py --seed 1
```
Keluaran: `results/123450070/metrics.json`, `pred_val.npy`, dan `training_log.json`.
