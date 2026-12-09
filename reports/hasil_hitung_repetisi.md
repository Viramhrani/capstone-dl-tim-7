# Hasil Evaluasi Hitung Repetisi (Ablation R0 vs R1) — Tim 7 (Sprint 2)

- **Berkas acuan:** `data\acuan_hitungan.csv` (14 kondisi validasi `P05, P06`, holdout `P07–P08` tidak disentuh).
- **Status verifikasi acuan:** `DRAF_AUDIT_KURVA_POSE_MENUNGGU_2_PENGHITUNG`
  *(Catatan jujur: angka `acuan_audit_kurva` diperoleh dari audit visual kurva sudut/sendi pose 18 detik—**bukan** angka instruksi 10. Kolom `penghitung_a` dan `penghitung_b` disiapkan untuk konfirmasi silang manual dua anggota tim sebelum klaim final.)*

## 1. Ringkasan Ablation R0 vs R1

| Varian Hitung Repetisi | Deskripsi | MAE (14 Kondisi Val) | Catatan |
|---|---|---:|---|
| Asumsi naif "instruksi 10" (ditolak) | Menebak 10 pada semua kondisi | 5.643 | Bukti empiris mengapa angka instruksi 10 tidak sah sebagai acuan |
| **R0 (Baseline 1 sendi tetap)** | `-siku_dy` + ambang prominence `0,12` tetap | **4.214** | Bagus di `putar bahu`, meleset pada `putar leher`, `pergelangan`, dan `angkat lengan` |
| **R1 (Sendi adaptif per kelas)** | Sendi/sudut per kelas + median filter + deteksi tahanan | **1.143** | Menurunkan MAE secara tajam dengan memanfaatkan prediksi kelas latihan |

## 2. MAE per Jenis Latihan

| Latihan | n Kondisi | MAE R0 | MAE R1 | Sinyal Utama R1 |
|---|---:|---:|---:|---|
| angkat kedua lengan | 4 | 1.000 | 0.500 | `-pergelangan_dy` + deteksi tahanan |
| peregangan pergelangan | 3 | 11.667 | 3.000 | `sudut_pergelangan` / `kelingking_dy` |
| putar bahu | 4 | 1.000 | 0.750 | `-siku_dy` |
| putar leher pelan | 3 | 5.333 | 0.667 | `kepala_yaw` (median filter 5f) |

## 3. Rincian 14 Kondisi Validasi (`P05–P06`, Jendela 28,0–46,0 s)

| No | Partisipan | Latihan | Tipe Gerak | Acuan (A / B) | Tebakan R0 | \|Galat R0\| | Tebakan R1 | \|Galat R1\| |
|---:|---|---|---|---|---:|---:|---:|---:|
| #1 | P06 | peregangan pergelangan | `tahan_bertahap` | 2.0 (-/-) | 1 | 1.0 | 3 | 1.0 |
| #2 | P06 | putar leher pelan | `siklus_berulang` | 8.0 (-/-) | 1 | 7.0 | 6 | 2.0 |
| #3 | P06 | putar leher pelan | `siklus_berulang` | 6.0 (-/-) | 0 | 6.0 | 6 | 0.0 |
| #4 | P06 | angkat kedua lengan | `tahan_isometrik` | 2.0 (-/-) | 2 | 0.0 | 1 | 1.0 |
| #5 | P06 | angkat kedua lengan | `tahan_isometrik` | 1.0 (-/-) | 0 | 1.0 | 1 | 0.0 |
| #6 | P06 | putar bahu | `siklus_berulang` | 9.0 (-/-) | 8 | 1.0 | 8 | 1.0 |
| #7 | P06 | putar bahu | `siklus_berulang` | 9.0 (-/-) | 8 | 1.0 | 8 | 1.0 |
| #41 | P05 | angkat kedua lengan | `tahan_isometrik` | 2.0 (-/-) | 0 | 2.0 | 1 | 1.0 |
| #42 | P05 | putar bahu | `siklus_berulang` | 11.0 (-/-) | 12 | 1.0 | 11 | 0.0 |
| #43 | P05 | angkat kedua lengan | `tahan_isometrik` | 1.0 (-/-) | 2 | 1.0 | 1 | 0.0 |
| #44 | P05 | putar bahu | `siklus_berulang` | 16.0 (-/-) | 15 | 1.0 | 15 | 1.0 |
| #45 | P05 | peregangan pergelangan | `siklus_berulang` | 18.0 (-/-) | 2 | 16.0 | 21 | 3.0 |
| #46 | P05 | peregangan pergelangan | `siklus_berulang` | 20.0 (-/-) | 2 | 18.0 | 25 | 5.0 |
| #47 | P05 | putar leher pelan | `siklus_berulang` | 6.0 (-/-) | 3 | 3.0 | 6 | 0.0 |
