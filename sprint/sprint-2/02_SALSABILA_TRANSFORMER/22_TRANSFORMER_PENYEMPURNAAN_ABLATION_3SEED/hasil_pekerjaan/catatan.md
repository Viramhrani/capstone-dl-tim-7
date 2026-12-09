# Catatan Model Patchify Transformer (NIM: 123450070 — Salsabila Putri Maharani, Sprint 2 · `#22`)

## 1. Penyempurnaan Sprint 2
Sesuai saran pembimbing (*"jangan membesarkan model; coba token sudut pose"*), `PatchTransformerKlasifikasi` tetap dijaga ramping pada **`32.692` parameter** (`Patchify 5 frame → 8 token`, `d_model=48`, `nhead=4`, `1` lapis `Pre-Norm TransformerEncoder`).

Penyempurnaan di Sprint 2 (`models/123450070/run.py`):
1. Menambahkan pemangkasan outlier ringan `torch.clamp(x, -10.0, 10.0)` di masukan untuk kestabilan antar-seed dan lintas-partisipan.
2. Menyediakan sakelar ablation `--patch (1|5|10)`, `--tanpa-pe`, `--fitur (semua|sudut)`, dan `--tanpa-koreksi` (`A0 vs A1`).
3. Menjalankan evaluasi 3 seed (`1, 2, 3`) dan validasi silang `LOPO-CV` 6 partisipan non-uji (`P01–P06`).

## 2. Tabel Ablation Sprint 2 (`seed = 1`, Holdout `P07–P08` Tersegel)

| Kelompok Ablation | Varian | `val_macro_f1` | `val_acc` | Parameter | Latensi PyTorch (ms) |
|---|---|---:|---:|---:|---:|
| **A0 vs A1 (Wajib)** | `A0`: Sebelum koreksi geser (`lag=0`, tanpa buang ekor blok) | 0,2567 | 0,2500 | 32.692 | - |
| **A0 vs A1 (Wajib)** | **`A1`: Koreksi jendela `28–46 s` + buang ekor blok (baku)** | **0,9819** | **0,9821** | 32.692 | 3,26 |
| **P0 vs P1 (Utama)** | `P0`: Piksel `12×9` + beda gerak (`216` fitur @ `2 fps`, patch=2) | 0,8411 | 0,8482 | 44.788 | - |
| **P0 vs P1 (Utama)** | **`P1`: Pose 33 titik MediaPipe (`36` fitur biomekanik)** | **0,9819** | **0,9821** | 32.692 | 3,26 |
| **Ukuran Patch** | `Patch = 1` (`40` token per frame) + `SinPE` | 1,0000 | 1,0000 | 25.780 | 3,47 |
| **Ukuran Patch** | **Sprint 2 Final: `Patch = 5` (`8` token) + `SinPE` + `clamp(±10)`** | **0,9819** | **0,9821** | 32.692 | 3,26 |
| **Ukuran Patch** | `Patch = 10` (`4` token) + `SinPE` | 0,9819 | 0,9821 | 41.332 | 3,25 |
| **Positional Encoding** | `Patch = 5` tanpa *Positional Encoding* (`NoPE`) | 0,9639 | 0,9643 | 32.692 | 4,35 |
| **Token Sudut Pose** | `Patch = 5` + token `12` sudut pose saja | 0,9725 | 0,9732 | 26.932 | 3,41 |

**Kesimpulan satu kalimat per ablation:**
- **A0 vs A1:** Koreksi `28–46 s` mengangkat F1 Transformer dari acak murni (`0,2567`) ke `0,9819` (`+0,7252`).
- **P0 vs P1:** Masukan titik pose meningkatkan F1 sebesar `+0,1408` dibanding piksel sekaligus memangkas jumlah parameter dan menjaga privasi wajah.
- **Positional Encoding:** Menghapus *Sinusoidal Positional Encoding* (`NoPE`) menurunkan F1 sebesar `-0,0180` (`0,9819 → 0,9639`), membuktikan urutan fase gerak krusial bagi *self-attention*.
- **Patch & Token Sudut:** Seluruh ukuran patch (`1/5/10`) maupun token sudut murni (`0,9725`, `26.932` param) tetap sangat tinggi dan cepat (`~3,3 ms`), membuktikan arsitektur Patchify kecil tidak gagal di data kecil seperti ViT berbasis citra mentah.

## 3. Hasil Konfigurasi Akhir 3 Seed & LOPO-CV (`data_hash = 6ba5043ae5c45b7be5631417843f7733`, `n_test = 0`)

| Evaluasi | Rincian | Macro-F1 (`mean ± std`) | Acc (`mean ± std`) | Voting Kondisi |
|---|---|---:|---:|---:|
| **Split Tetap 3 Seed (`P05–P06`)** | Seed 1: `0,9819`, Seed 2: `0,9818`, Seed 3: `0,9909` | **`0,9849 ± 0,0043`** *(**#1 DL split tetap!**)* | **`0,9851 ± 0,0042`** | **`14/14` (`1,0000`)** |
| **LOPO-CV 6 Non-Uji (`P01–P06`)** | `P01=0,9844`, `P02=1,0000`, `P03=0,8801`, `P04=1,0000`, `P05=0,9686`, `P06=1,0000` | **`0,9722 ± 0,0427`** *(**#2 di tim!**)* | — | — |

## 4. Reproduksi
```bash
python models/123450070/run.py --seed 1
python models/123450070/run.py --seed 2
python models/123450070/run.py --seed 3
python -m src.protokol.jalankan_ablasi_sprint2
```
