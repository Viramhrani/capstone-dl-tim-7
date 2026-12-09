# Catatan Model 1D-CNN (NIM: 122450129 — Vira Putri Maharani, Sprint 2 · `#20`)

## 1. Penyempurnaan Sprint 2 atas Temuan Sprint 1
Pada Sprint 1, `TemporalCNN` (`BatchNorm1d`) mencapai `val_macro_f1 = 0,9359` dan meleset pada **Kondisi `#47` (`P05`, `putar leher pelan`)** karena fitur jangkar bahu `bahu_L_dx/bahu_R_dx` mengalami lonjakan z-score hingga **`171,76`** sehingga mendistorsi statistik berjalan `BatchNorm1d`.

Penyempurnaan yang diterapkan di Sprint 2 (`models/122450129/run.py`):
1. **Mengganti `BatchNorm1d` → `GroupNorm(8, C)`** pada seluruh 3 blok konvolusi (`32 → 48 → 48`) agar normalisasi dilakukan **per sampel** dan kebal pergeseran distribusi antar-partisipan.
2. **Menambahkan pemangkasan outlier ringan `torch.clamp(x, -10.0, 10.0)`** di sisi model (tanpa mengubah `data/MANIFEST.json` maupun `data_hash`) untuk membatasi lonjakan z-score ekstrem pada `#47`.
3. **Menjaga arsitektur tetap ramping:** `3` blok `Conv1d` multi-dilation `(1, 2, 4)` + `DualPool(avg+max, 4 bin)` + MLP `384 → 64 → 4` (**`45.636` parameter**, `184,19 KB` saat diekspor ke ONNX).

## 2. Tabel Ablation Sprint 2 (`seed = 1`, Holdout `P07–P08` Tersegel)

| Kelompok Ablation | Varian | `val_macro_f1` | `val_acc` | Parameter | Latensi PyTorch (ms) |
|---|---|---:|---:|---:|---:|
| **A0 vs A1 (Wajib)** | `A0`: Sebelum koreksi geser (`lag=0`, tanpa buang ekor blok) | 0,2149 | 0,2143 | 45.636 | - |
| **A0 vs A1 (Wajib)** | **`A1`: Koreksi jendela `28–46 s` + buang ekor blok (baku)** | **0,9725** | **0,9732** | 45.636 | 4,29 |
| **P0 vs P1 (Utama)** | `P0`: Piksel `12×9` + beda gerak (`216` fitur @ `2 fps`) | 0,7927 | 0,8036 | 93.700 | - |
| **P0 vs P1 (Utama)** | **`P1`: Pose 33 titik MediaPipe (`36` fitur biomekanik)** | **0,9725** | **0,9732** | 45.636 | 4,29 |
| **Normalisasi & Outlier** | Sprint 1: `BatchNorm1d` + tanpa clamp | 0,9359 | 0,9375 | 45.636 | 3,81 |
| **Normalisasi & Outlier** | `GroupNorm(8)` tanpa clamp | 0,9451 | 0,9464 | 45.636 | 4,23 |
| **Normalisasi & Outlier** | **Sprint 2 Final: `GroupNorm(8)` + `clamp(±10)` + dilation `(1,2,4)`** | **0,9725** | **0,9732** | 45.636 | 4,29 |
| **Arsitektur & Fitur** | Konvolusi standar dilation `(1,1,1)` + `GroupNorm(8)` + `clamp(±10)` | 0,9909 | 0,9911 | 45.636 | 2,29 |
| **Arsitektur & Fitur** | Fitur sudut pose saja (`12` fitur) + `GroupNorm(8)` + `clamp(±10)` | 0,9816 | 0,9821 | 41.796 | 4,62 |

**Kesimpulan satu kalimat per ablation:**
- **A0 vs A1:** Koreksi geser `28–46 s` mengangkat F1 CNN dari mendekati acak (`0,2149`) menjadi `0,9725` (`+0,7576`), membuktikan protokol L2 mutlak diperlukan.
- **P0 vs P1:** Representasi pose MediaPipe mengungguli fitur piksel+gerak sebesar `+0,1798` Macro-F1 sekaligus meniadakan kebutuhan menyimpan citra wajah.
- **Normalisasi & Clamp:** Kombinasi `GroupNorm(8) + clamp(±10)` menyembuhkan kegagalan Kondisi `#47` dan meningkatkan F1 seed 1 dari `0,9359` (Sprint 1) menjadi `0,9725` (`+0,0366`) dengan voting kondisi sempurna `14/14`.
- **Dilation & Fitur Sudut:** Pada klip 4 detik, konvolusi lokal `(1,1,1)` dan 12 fitur sudut murni keduanya melampaui `0,98` F1, menunjukkan sinyal sudut sendi lokal sangat kuat untuk klasifikasi latihan.

## 3. Hasil Konfigurasi Akhir 3 Seed & LOPO-CV (`data_hash = 6ba5043ae5c45b7be5631417843f7733`, `n_test = 0`)

| Evaluasi | Rincian | Macro-F1 (`mean ± std`) | Acc (`mean ± std`) | Voting Kondisi |
|---|---|---:|---:|---:|
| **Split Tetap 3 Seed (`P05–P06`)** | Seed 1: `0,9725`, Seed 2: `0,9730`, Seed 3: `0,9909` | **`0,9788 ± 0,0086`** | **`0,9792 ± 0,0084`** | **`14/14` (`1,0000`)** |
| **LOPO-CV 6 Non-Uji (`P01–P06`)** | `P01=0,9844`, `P02=1,0000`, `P03=0,9028`, `P04=1,0000`, `P05=0,9844`, `P06=0,9772` | **`0,9748 ± 0,0333`** *(**#1 terbaik di tim!**)* | — | — |

Karena meraih **generalitas lintas-partisipan tertinggi (`#1 LOPO-CV 0,9748 ± 0,0333`)**, ukuran ONNX sangat ringkas (`184,19 KB`), dan latensi CPU ONNX hanya **`0,606 ms/klip`**, jalur CNN terpilih sebagai pengklasifikasi utama pada **Purwarupa B-min (`#27`)**.

## 4. Reproduksi
```bash
python models/122450129/run.py --seed 1
python models/122450129/run.py --seed 2
python models/122450129/run.py --seed 3
python -m src.protokol.jalankan_ablasi_sprint2
```
