# Catatan Model Temporal Autoencoder (NIM: 123450073 - Monica Patricia Tanjung)

## Arsitektur Model
- **Jalur:** Autoencoder (AE - Temporal Representation Learning)
- **Input:** Sekuens temporal `[N, 190, 36]` setelah trimming 10 frame pertama.
- **Struktur:** encoder `Conv1d(36 → 24 → 8, kernel 5, stride 2)` + ReLU, decoder `ConvTranspose1d(8 → 24 → 36)` untuk merekonstruksi pose, dan `AdaptiveAvgPool1d(12)` pada representasi laten 8 dimensi sebelum MLP `96 → 32 → 1`.
- **Alasan bottleneck 8:** encoder memaksa model membuang noise postural dan mempertahankan dinamika osilasi utama. Uji latent 8/16/24 menunjukkan latent 8 paling seimbang antara akurasi dan ukuran model.
- **Panjang rekonstruksi:** decoder menghasilkan 192 frame untuk input 190 frame; rekonstruksi dipotong ke panjang asli saat menghitung loss.

## Alasan Optimizer & Loss
- **Optimizer:** AdamW, learning rate `1e-3`, weight decay `1e-4`, cosine annealing, batch 8, gradient clipping norm 2,0.
- **Loss:** joint loss `0,3 × MSE(rekonstruksi) + L1(regresi repetisi)`. Bobot rekonstruksi kecil karena target utama adalah jumlah repetisi, bukan rekonstruksi pose.
- **Target:** distandarkan dengan mean/std data latih dan dikembalikan sebelum evaluasi.
- **Early stopping:** maksimum 80 epoch, patience 20, checkpoint terbaik dipilih dari validation MAE. Data uji P07/P08 tidak dipakai pada Sprint 1.

## Regularisasi & Augmentasi
- Bottleneck laten sempit (8 dimensi), dropout 0,2 pada kepala regresi, dan weight decay AdamW.
- Augmentasi ringan untuk 40 sampel latih: geser waktu ±10 frame, noise Gaussian 0,01, skala amplitudo 0,9–1,1, dan channel dropout 5%.

## Pencarian Hyperparameter / Arsitektur
| Konfigurasi | Latent | Recon weight | LR | Val MAE |
|---|---:|---:|---:|---:|
| Conv AE | 8 | 0,3 | 1e-3 | 0,2299 |
| Conv AE | 16 | 0,3 | 1e-3 | 0,2676 |
| Conv AE | 24 | 0,3 | 1e-3 | 0,2359 |
| Conv AE | 16 | 0,0 (tanpa rekonstruksi) | 1e-3 | 0,3979 |
| **Conv AE (final, seed 1)** | **8** | **0,3** | **1e-3** | **0,2545** |

Angka eksplorasi adalah satu run pada validation P06; angka final diambil dari `results/123450073/metrics.json`. Operasi CPU dapat menggeser MAE sekitar ±0,02–0,03 antarrun.

## Ablation
1. **Dengan vs tanpa loss rekonstruksi:** tanpa rekonstruksi (`recon_weight=0`) val_MAE 0,3979; dengan rekonstruksi 0,3 val_MAE 0,2299 (eksplorasi) dan 0,2545 (run final). Rekonstruksi pose membantu regularisasi representasi laten.
2. **Ukuran latent 8 vs 16 vs 24:** latent 8 (0,2299) lebih baik daripada latent 16 (0,2676) dan latent 24 (0,2359) pada eksplorasi; latent yang lebih besar menambah kapasitas tetapi tidak menambah informasi yang berguna untuk 40 sampel latih.
3. **Temporal pooling 12 bin:** menggantikan mean pooling global agar jumlah siklus tidak hilang; varian mean pooling pada kerangka awal berada di atas MAE 3.

## Reproduksi
```bash
python models/123450073/run.py --seed 1
```
Keluaran: `results/123450073/metrics.json`, `results/123450073/pred_val.npy`, dan `results/123450073/training_log.json`.

## Catatan Integritas
Tidak ada fallback non-AE. Model mewajibkan PyTorch; `requirements.txt` tim sudah memuat `torch>=2.2`. Data uji hanya dipakai bila `--final` diberikan pada sprint terakhir.
