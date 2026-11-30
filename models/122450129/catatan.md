# Catatan Model 1D-CNN (NIM: 122450129 — Vira Putri Maharani)

## Arsitektur Model (`TemporalCNN`)
- **Jalur:** CNN (1D Temporal Multi-Dilation Convolution — Modul 05)
- **Masukan:** Klip pose 33 titik MediaPipe ter-ringkas `[N, 40, 36]` (`4,0` detik @ `10 fps`, `36` fitur biomekanik tubuh atas) dari sesi primer asli 16 Nov 2026.
- **Struktur:**
  1. `Conv1d(36 → 32, kernel=5, padding=2, dilation=1) + BatchNorm1d + ReLU + Dropout1d(0,15)`
  2. `Conv1d(32 → 48, kernel=5, padding=4, dilation=2) + BatchNorm1d + ReLU + Dropout1d(0,15)`
  3. `Conv1d(48 → 48, kernel=3, padding=4, dilation=4) + BatchNorm1d + ReLU`
  4. **Dual Temporal Pooling:** `AdaptiveAvgPool1d(4)` digabung dengan `AdaptiveMaxPool1d(4)` (`384` fitur) untuk mempertahankan pola rata-rata postur sekaligus puncak ekskursi sendi pada 4 segmen waktu.
  5. **Kepala Klasifikasi:** `Dropout(0,30) → Linear(384 → 64) → ReLU → Dropout(0,20) → Linear(64 → 4)`.
- **Jumlah parameter:** **`45.636`** (`~178 KB` FP32) · **Latensi inferensi CPU:** **`9,31 ms/klip`**.

## Alasan Optimizer, Loss, dan Early Stopping
- **Optimizer:** `AdamW(lr=1e-3, weight_decay=1e-3)` + `CosineAnnealingLR(T_max=120)` + `clip_grad_norm_(2,0)`, `batch_size=32`.
- **Loss:** `CrossEntropyLoss(label_smoothing=0,05)` untuk mencegah kepercayaan berlebih pada 4 partisipan latih (`P01–P04`).
- **Early stopping:** maksimum `120` epoch, `patience=25`, memilih checkpoint dengan `val_macro_f1` tertinggi pada validasi `P05–P06`. Data uji `P07–P08` tidak disentuh (`n_test = 0`).

## Regularisasi & Augmentasi (Khusus Batch Latih)
- `BatchNorm1d`, `Dropout1d(0,15)`, `Dropout(0,30/0,20)`, `weight_decay=1e-3`, dan `label_smoothing=0,05`.
- Augmentasi khusus data latih: geser waktu acak `±3` frame (`torch.roll`), skala amplitudo `0,90–1,10`, derau Gaussian `0,03`, dan *channel dropout* `5%`.

## Hasil Sprint 1 (`seed = 1`, `data_hash = 6ba5043ae5c45b7be5631417843f7733`)
| Pembanding | `val_macro_f1` | `val_acc` | Voting Kondisi (14) | Latensi (ms) |
|---|---:|---:|---:|---:|
| **1D-CNN Multi-Dilation (`122450129`)** | **0,9359** | **0,9375** | 13/14 (0,9286) | **9,31** |
| Baseline Starter (MLP) | 0,8848 | 0,8839 | 14/14 (1,0000) | - |
| Pembanding Non-DL (RF 180 fitur) | 0,9726 | 0,9732 | 14/14 (1,0000) | 184,18 |

- **F1 per kelas:** `angkat kedua lengan = 0,9846`, `peregangan pergelangan = 0,9796`, `putar bahu = 0,8955`, `putar leher pelan = 0,8837`.
- **Analisis kesalahan:** Satu-satunya kondisi meleset adalah **Kondisi `#47` (`P05`, `putar leher pelan` → `putar bahu`, `5/8` klip)**. Statistik z-score menunjukkan fitur jangkar `bahu_L_dx/bahu_R_dx` melonjak hingga `171,76` pada `#47`, mengganggu statistik berjalan `BatchNorm1d`.
- **Rencana ablasi Sprint 2:** (1) mengganti `BatchNorm1d → GroupNorm/LayerNorm` agar tahan pergeseran partisipan, (2) membandingkan multi-dilation `(1,2,4)` vs konvolusi standar `(1,1,1)` pada 3 seed (`1, 2, 3`), dan (3) ekspor ONNX.

## Reproduksi & Uji Asap
```bash
python models/122450129/uji_simulasi.py
python models/122450129/run.py --seed 1
```
Keluaran: `results/122450129/metrics.json`, `pred_val.npy`, dan `training_log.json`.
