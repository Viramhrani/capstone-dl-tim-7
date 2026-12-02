# Hasil Komparasi Tim 7 — Penghitung Repetisi Peregangan Meja Kerja (Ruang Cerdas 5 Volt)

- **Tugas aktif:** `klasifikasi` (4 latihan peregangan dari data primer asli sesi 16 Nov 2026)
- **`data_hash` protokol beku:** `6ba5043ae5c45b7be5631417843f7733` (KONSISTEN 100%)
- **Status data uji holdout:** Data uji P07-P08 tersegel (`n_test = 0`, sesuai Sprint 1)
- **Split partisipan:** Latih `P01-P04` (224 klip), Validasi `P05-P06` (112 klip / 14 kondisi), Uji `P07-P08` (112 klip — belum disentuh).
- **Catatan pembanding non-DL:** kolom `Parameter` untuk `pembanding_rf` menunjukkan total simpul (*tree nodes*) pada 200 pohon keputusan.

## Perbandingan Kinerja Validasi (P05-P06)

| Model / Anggota | Jalur | Seed | Val Macro-F1 | Val Acc | Voting Kondisi (14) | Parameter | Latensi (ms) | Durasi (s) | Perangkat |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline Starter (MLP) | `baseline` | 1 | 0.8848 | 0.8839 | 14/14 (1.0000) | - | - | 1.4 | cpu laptop |
| Pembanding Non-DL (RF) | `non-dl-rf` | 1 | 0.9726 | 0.9732 | 14/14 (1.0000) | 3.266 | 184.18 | 4.4 | cpu laptop |
| 122450129 (Vira — CNN) | `cnn` | 1 | 0.9359 | 0.9375 | 13/14 (0.9286) | 45.636 | 9.31 | 28.6 | cpu laptop |
| 123450063 (Arya — RNN) | `rnn` | 1 | 0.9805 | 0.9821 | 14/14 (1.0000) | 37.572 | 15.84 | 64.3 | cpu laptop |
| 123450070 (Salsabila — TRF) | `trf` | 1 | 0.9819 | 0.9821 | 14/14 (1.0000) | 32.692 | 3.06 | 21.1 | cpu laptop |
| 123450073 (Monica — AE) | `ae` | 1 | 0.9250 | 0.9286 | 13/14 (0.9286) | 11.932 | 14.29 | 45.2 | cpu laptop |

Rincian F1 per kelas, confusion matrix 4x4, kinerja `P05` vs `P06`, dan daftar kondisi validasi yang meleset tersedia pada `reports/analisis_kesalahan.md`.
