# Catatan Model Bidirectional GRU (NIM: 123450063 — Arya Muda Siregar)

## Arsitektur Model (`BiGRUKlasifikasi`)
- **Jalur:** RNN (1-Layer Bidirectional GRU — Modul 07–08)
- **Masukan:** Klip pose 33 titik MediaPipe ter-ringkas `[N, 40, 36]` (`4,0` detik @ `10 fps`, `36` fitur biomekanik tubuh atas) dari sesi primer asli 16 Nov 2026.
- **Struktur:**
  1. `nn.GRU(input_size=36, hidden_size=48, num_layers=1, batch_first=True, bidirectional=True)` → keluaran `[B, 40, 96]` membaca transisi fase gerakan secara maju dan mundur.
  2. `LayerNorm(96) + Dropout(0,25)` per langkah waktu (menjaga kestabilan lintas partisipan).
  3. **Mean + Max Temporal Pooling:** menggabungkan `h.mean(dim=1)` dan `h.max(dim=1)` (`192` fitur) agar tidak bergantung pada satu frame akhir saja.
  4. **Kepala Klasifikasi:** `Linear(192 → 64) → ReLU → Dropout(0,30) → Linear(64 → 4)`.
- **Jumlah parameter:** **`37.572`** (`~147 KB` FP32) · **Latensi inferensi CPU:** **`15,84 ms/klip`**.

## Alasan Optimizer, Loss, dan Early Stopping
- **Optimizer:** `AdamW(lr=1,5e-3, weight_decay=1e-3)` + `CosineAnnealingLR(T_max=110)` + `clip_grad_norm_(2,0)` untuk mencegah lonjakan gradien recurrent.
- **Loss:** `CrossEntropyLoss(label_smoothing=0,05)`, `batch_size=32`.
- **Early stopping:** maksimum `110` epoch, `patience=25`, checkpoint terbaik (`best_epoch = 2`) dipilih dari `val_macro_f1` pada `P05–P06`; data uji `P07–P08` tersegel (`n_test = 0`).

## Regularisasi & Augmentasi
- `LayerNorm(96)`, `Dropout(0,25/0,30)`, `weight_decay=1e-3`, `label_smoothing=0,05`, dan *gradient clipping* `2,0`.
- Augmentasi khusus batch latih: geser waktu `±3` frame, skala `0,90–1,10`, derau Gaussian `0,03`, *channel dropout* `5%`.

## Hasil Sprint 1 (`seed = 1`, `data_hash = 6ba5043ae5c45b7be5631417843f7733`)
| Pembanding | `val_macro_f1` | `val_acc` | Voting Kondisi (14) | Latensi (ms) |
|---|---:|---:|---:|---:|
| **Bi-GRU 1-Lapis (`123450063`)** | **0,9805** | **0,9821** | **14/14 (1,0000)** | **15,84** |
| Baseline Starter (MLP) | 0,8848 | 0,8839 | 14/14 (1,0000) | - |
| Pembanding Non-DL (RF 180 fitur) | 0,9726 | 0,9732 | 14/14 (1,0000) | 184,18 |

- **Keseimbangan lintas partisipan terbaik:** Akurasi pada `P05` (`0,9821`) dan `P06` (`0,9821`) identik; hanya `2` dari `112` klip validasi yang salah (`0` kondisi meleset pada voting mayoritas).
- **Mengapa tahan terhadap lonjakan z-score `#47`:** `LayerNorm(96)` menormalisasi aktivasi per sampel dan per langkah waktu sehingga tidak terdampak pergeseran statistik batch antar-partisipan.
- **Rencana ablasi Sprint 2:** (1) Unidirectional GRU vs Bidirectional GRU, (2) Mean+Max pooling vs `h_last`, (3) pelatihan 3 seed (`1, 2, 3`) dan integrasi estimasi repetisi + ONNX.

## Reproduksi
```bash
python models/123450063/run.py --seed 1
```
Keluaran: `results/123450063/metrics.json`, `pred_val.npy`, dan `training_log.json`.
