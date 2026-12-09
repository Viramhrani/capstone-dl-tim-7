# Hasil Komparasi Tim 7 — Sprint 2 (Ruang Cerdas 5 Volt)

- **Tugas aktif:** `klasifikasi` (4 latihan peregangan dari data primer asli sesi 16 Nov 2026, status protokol **L2**)
- **`data_hash` protokol beku:** `6ba5043ae5c45b7be5631417843f7733` (KONSISTEN 100%)
- **Status data uji holdout:** Data uji holdout `P07-P08` tersegel (`n_test = 0`, patuh aturan Sprint 2)
- **Split partisipan:** Latih `P01-P04` (224 klip), Validasi `P05-P06` (112 klip / 14 kondisi), Uji `P07-P08` (112 klip — belum disentuh).
- **Catatan pembanding non-DL:** kolom `Parameter / Simpul` untuk `pembanding_rf` menunjukkan total simpul (*tree nodes*) pada 200 pohon keputusan; pembanding non-DL & baseline menjadi batas bawah komparasi.

## 1. Perbandingan Kinerja Validasi Multi-Seed (`mean ± std`)

| Model / Anggota | Jalur | Seeds | Val Macro-F1 (mean ± std) | Val Acc (mean ± std) | Voting Kondisi (14) | Parameter / Simpul | Latensi (ms) | Durasi Mean (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Baseline Starter (MLP) | `baseline` | `1,2,3` | 0.8651 ± 0.0145 | 0.8631 ± 0.0152 | 13/14 (0.9286) | - | - | 0.3 |
| Pembanding Non-DL (RF) | `non-dl-rf` | `1,2,3` | 0.9883 ± 0.0115 | 0.9881 ± 0.0111 | 14/14 (1.0000) | 3.240 | 103.33 | 3.4 |
| 122450129 (Vira — CNN) | `cnn` | `1,2,3` | 0.9788 ± 0.0086 | 0.9792 ± 0.0084 | 14/14 (1.0000) | 45.636 | 3.35 | 16.5 |
| 123450063 (Arya — RNN) | `rnn` | `1,2,3` | 0.9747 ± 0.0092 | 0.9762 ± 0.0084 | 14/14 (1.0000) | 37.572 | 21.66 | 39.6 |
| 123450070 (Salsabila — TRF) | `trf` | `1,2,3` | 0.9849 ± 0.0043 | 0.9851 ± 0.0042 | 14/14 (1.0000) | 32.692 | 3.31 | 9.6 |
| 123450073 (Monica — AE) | `ae` | `1,2,3` | 0.9786 ± 0.0047 | 0.9792 ± 0.0042 | 14/14 (1.0000) | 11.932 | 2.29 | 16.6 |

## 2. Snapshot Berkas Baku `results/*/metrics.json` (Seed Terakhir Terverifikasi)

| Model / Anggota | Jalur | Seed Aktif (`metrics.json`) | Val Macro-F1 | Val Acc | Perangkat |
|---|---|---:|---:|---:|---|
| Baseline Starter (MLP) | `baseline` | 3 | 0.8601 | 0.8571 | cpu laptop |
| Pembanding Non-DL (RF) | `non-dl-rf` | 3 | 0.9922 | 0.9911 | cpu laptop |
| 122450129 (Vira — CNN) | `cnn` | 3 | 0.9909 | 0.9911 | cpu laptop |
| 123450063 (Arya — RNN) | `rnn` | 3 | 0.9819 | 0.9821 | cpu laptop |
| 123450070 (Salsabila — TRF) | `trf` | 3 | 0.9909 | 0.9911 | cpu laptop |
| 123450073 (Monica — AE) | `ae` | 3 | 0.9819 | 0.9821 | cpu laptop |

Rincian F1 per kelas, confusion matrix 4x4, diagnostik pasangan sulit (`pergelangan ↔ angkat lengan` & `leher ↔ putar bahu`), dan kinerja `P05` vs `P06` tersedia pada `reports/analisis_kesalahan.md`.
