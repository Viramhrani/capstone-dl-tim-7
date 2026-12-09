# Rekap Eksperimen Ablation & LOPO-CV Sprint 2 — Tim 7

Dijalankan oleh `python -m src.protokol.jalankan_ablasi_sprint2` (seed=1, holdout `P07–P08` tidak disentuh, durasi total `1366.9 s`).

## 1. Ablation Wajib: Sebelum (`A0`) vs Sesudah Koreksi (`A1: 28–46 s`)

| Jalur | Val Macro-F1 `A0` (Tanpa Koreksi) | Val Macro-F1 `A1` (Koreksi 28–46 s) | Kenaikan (`ΔF1`) |
|---|---:|---:|---:|
| Non-DL RF | 0.1396 | **0.9726** | +0.8330 |
| CNN (122450129) | 0.2149 | **0.9725** | +0.7576 |
| RNN (123450063) | 0.2391 | **0.9805** | +0.7414 |
| Transformer (123450070) | 0.2567 | **0.9819** | +0.7252 |
| Autoencoder (123450073) | 0.2688 | **0.9819** | +0.7131 |

## 2. Ablation Utama: Piksel+Gerak (`P0`) vs Titik Pose 33 Titik (`P1`)

| Jalur | Val Macro-F1 `P0` (Piksel 12×9 + Gerak) | Val Macro-F1 `P1` (Pose 36 Fitur) | Kenaikan (`ΔF1`) |
|---|---:|---:|---:|
| Non-DL RF | 0.6863 | **0.9726** | +0.2863 |
| CNN (122450129) | 0.7927 | **0.9725** | +0.1798 |
| RNN (123450063) | 0.8718 | **0.9805** | +0.1087 |
| Transformer (123450070) | 0.8411 | **0.9819** | +0.1408 |

## 3. Ablation Jalur CNN (`122450129` — #20)

| Varian | Val Macro-F1 | Val Acc | Parameter | Latensi (ms) |
|---|---:|---:|---:|---:|
| Sprint 1: BatchNorm1d + tanpa clamp | 0.9359 | 0.9375 | 45.636 | 3.81 |
| GroupNorm(8) tanpa clamp | 0.9451 | 0.9464 | 45.636 | 4.23 |
| Sprint 2 Final: GroupNorm(8) + clamp(±10) + multi-dilation (1.2.4) | 0.9725 | 0.9732 | 45.636 | 4.29 |
| Konvolusi standar dilation (1.1.1) + GroupNorm(8) + clamp(±10) | 0.9909 | 0.9911 | 45.636 | 2.29 |
| Fitur sudut saja (12 fitur) + GroupNorm(8) | 0.9816 | 0.9821 | 41.796 | 4.62 |

## 4. Ablation Jalur RNN (`123450063` — #21)

| Varian | Val Macro-F1 | Val Acc | Parameter | Latensi (ms) |
|---|---:|---:|---:|---:|
| Sprint 2 Final: Bi-GRU + MeanMax + clamp(±10) | 0.9805 | 0.9821 | 37.572 | 79.66 |
| Sprint 1: Bi-GRU + MeanMax tanpa clamp | 0.9805 | 0.9821 | 37.572 | 17.88 |
| Unidirectional GRU + MeanMax | 0.9909 | 0.9911 | 18.948 | 9.93 |
| Bi-GRU + h_last pooling | 0.9472 | 0.9464 | 31.428 | 18.22 |
| Bi-GRU + sudut pose saja (12 fitur) | 0.9896 | 0.9911 | 30.660 | 15.05 |

## 5. Ablation Jalur Transformer (`123450070` — #22)

| Varian | Val Macro-F1 | Val Acc | Parameter | Latensi (ms) |
|---|---:|---:|---:|---:|
| Sprint 2 Final: Patch=5 (8 token) + SinPE + clamp(±10) | 0.9819 | 0.9821 | 32.692 | 3.26 |
| Patch=1 (40 token per-frame) + SinPE | 1.0000 | 1.0000 | 25.780 | 3.47 |
| Patch=10 (4 token) + SinPE | 0.9819 | 0.9821 | 41.332 | 3.25 |
| Patch=5 tanpa Positional Encoding (NoPE) | 0.9639 | 0.9643 | 32.692 | 4.35 |
| Patch=5 + token sudut pose saja (12 fitur) | 0.9725 | 0.9732 | 26.932 | 3.41 |

## 6. Ablation Jalur Autoencoder (`123450073` — #23)

| Varian | Val Macro-F1 | Val Acc | Val Recon MSE | Parameter | Latensi (ms) |
|---|---:|---:|---:|---:|---:|
| Sprint 1: BatchNorm1d + latent=12 + w=0.30 tanpa clamp | 0.9250 | 0.9286 | 12.5607 | 11.932 | 2.29 |
| Sprint 2 Final: GroupNorm(4) + latent=12 + w=0.15 + clamp(±10) | 0.9819 | 0.9821 | 0.8056 | 11.932 | 1.99 |
| GroupNorm(4) + w=0.00 (tanpa rekonstruksi) | 0.9818 | 0.9821 | 1.1065 | 11.932 | 2.34 |
| GroupNorm(4) + w=0.30 (rekonstruksi lebih kuat) | 0.9819 | 0.9821 | 0.8009 | 11.932 | 2.28 |
| GroupNorm(4) + bottleneck latent=8 | 0.9831 | 0.9821 | 0.7930 | 10.672 | 2.40 |
| GroupNorm(4) + bottleneck latent=24 | 0.9831 | 0.9821 | 0.9546 | 15.712 | 1.89 |

## 7. Ablation Pembanding Non-DL (`#24`)

| Varian | Val Macro-F1 | Val Acc | Simpul / SV | Latensi (ms) |
|---|---:|---:|---:|---:|
| RF 200 pohon — 36 fitur pose lengkap (180 stat). cw=None (baku) | 0.9726 | 0.9732 | 3.266 | 69.13 |
| RF 200 pohon — 36 fitur pose lengkap. cw=balanced | 0.9831 | 0.9821 | 3.256 | 80.23 |
| RF 200 pohon — 12 sudut pose saja (60 stat) | 0.9545 | 0.9554 | 4.058 | 79.20 |
| RF 200 pohon — 24 koordinat relatif saja (120 stat) | 0.9896 | 0.9911 | 3.434 | 84.97 |
| RBF-SVM ringan — 36 fitur pose lengkap (180 stat) | 0.8554 | 0.8661 | 81 | 4.57 |
| RBF-SVM ringan — 12 sudut pose saja (60 stat) | 0.9223 | 0.9286 | 81 | 4.38 |

## 8. Validasi Silang Leave-One-Participant-Out (LOPO-CV 6 Non-Uji: `P01–P06`)

| Jalur | `P01` | `P02` | `P03` | `P04` | `P05` | `P06` | **LOPO Mean ± Std** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Non-DL RF | 0.9844 | 1.0000 | 0.8547 | 0.9844 | 0.9844 | 0.9758 | **0.9639 ± 0.0494** |
| Non-DL RBF-SVM | 0.9844 | 1.0000 | 0.8547 | 0.9036 | 0.8437 | 0.9758 | **0.9270 ± 0.0629** |
| CNN (122450129) | 0.9844 | 1.0000 | 0.9028 | 1.0000 | 0.9844 | 0.9772 | **0.9748 ± 0.0333** |
| RNN (123450063) | 0.9844 | 1.0000 | 0.9028 | 0.9188 | 0.9844 | 0.9758 | **0.9610 ± 0.0365** |
| Transformer (123450070) | 0.9844 | 1.0000 | 0.8801 | 1.0000 | 0.9686 | 1.0000 | **0.9722 ± 0.0427** |
| Autoencoder (123450073) | 0.9844 | 1.0000 | 0.8851 | 0.9692 | 0.9844 | 1.0000 | **0.9705 ± 0.0396** |
