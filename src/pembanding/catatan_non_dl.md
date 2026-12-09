# Catatan Analis Utama — Pembanding Non-DL & Hitung Puncak Sprint 2 (`#24`)

**Penanggung Jawab:** Salsabila Putri Maharani (`123450070` — Analis Utama & Integrator)  
**Kode:** `src/pembanding/fitur_sendi_rf.py`, `src/tim/hitung_repetisi.py`, `src/protokol/jalankan_ablasi_sprint2.py`  
**Protokol:** Data primer asli 16 Nov (`data_hash = 6ba5043ae5c45b7be5631417843f7733`, holdout `P07–P08` tersegel `n_test = 0`).

---

## 1. Peran Pembanding Non-DL di Sprint 2
Sesuai kartu `#24`, pembanding non-DL berfungsi sebagai alat ukur batas bawah/referensi domain bagi seluruh 4 jalur Deep Learning sekaligus dasar komputasi deteksi puncak untuk hitung repetisi. Pada Sprint 2, kami melakukan:
1. Evaluasi **3 seed (`1, 2, 3`)** untuk `RandomForestClassifier` (200 pohon, `180` fitur statistik biomekanik) dan `baseline` starter MLP.
2. **Ablation non-DL lengkap (`seed = 1`):** `A0 vs A1`, `P0 (Piksel+gerak) vs P1 (Pose 36)`, subset fitur (`36 semua` vs `12 sudut pose` vs `24 koordinat relatif`), bobot kelas (`None` vs `balanced`), serta komparasi model ringan **`RandomForest` vs `RBF-SVM`**.
3. **Validasi silang LOPO-CV 6 non-uji (`P01–P06`)** untuk menguji generalisasi antar-partisipan non-DL vs DL.
4. **Ablation hitung repetisi non-DL (`R0` vs `R1`)** berbasis deteksi puncak sinyal sudut/sendi pose pada `14` kondisi validasi `data/acuan_hitungan.csv`.

---

## 2. Tabel Ablation Pembanding Non-DL Klasifikasi (`seed = 1`)

| Kelompok Ablation | Varian Non-DL | `val_macro_f1` | `val_acc` | Simpul / SV | Latensi CPU (ms) |
|---|---|---:|---:|---:|---:|
| **A0 vs A1 (Wajib)** | RF 200 pohon — `A0` (sebelum koreksi `lag=0`) | 0,1396 | 0,1429 | 3.500+ | - |
| **A0 vs A1 (Wajib)** | **RF 200 pohon — `A1` (koreksi `28–46 s`, baku)** | **0,9726** | **0,9732** | 3.266 | 69,13–103,33 |
| **P0 vs P1 (Utama)** | RF 200 pohon — `P0` (piksel `12×9` + gerak) | 0,6863 | 0,6875 | - | - |
| **P0 vs P1 (Utama)** | **RF 200 pohon — `P1` (pose 33 titik, 180 stat)** | **0,9726** | **0,9732** | 3.266 | 69,13–103,33 |
| **Bobot Kelas** | RF 200 pohon — 36 fitur lengkap, `class_weight=balanced` | 0,9831 | 0,9821 | 3.256 | 80,23 |
| **Subset Fitur** | RF 200 pohon — `12` sudut pose saja (`60` stat) | 0,9545 | 0,9554 | 4.058 | 79,20 |
| **Subset Fitur** | RF 200 pohon — `24` koordinat relatif saja (`120` stat) | 0,9896 | 0,9911 | 3.434 | 84,97 |
| **Kandidat Ringan** | `RBF-SVM` — 36 fitur lengkap (`180` stat) | 0,8554 | 0,8661 | 81 SV | 4,57 |
| **Kandidat Ringan** | `RBF-SVM` — `12` sudut pose saja (`60` stat) | 0,9223 | 0,9286 | 81 SV | 4,38 |

**Kesimpulan utama Analis:**
- Pada **split tetap `P05–P06` (3 seed)**, Random Forest sangat kuat (**`0,9883 ± 0,0115`**; Seed 1 `0,9726`, Seed 2 `1,0000`, Seed 3 `0,9922`), jauh di atas `baseline` starter MLP (**`0,8651 ± 0,0145`**).
- Namun, pada **LOPO-CV 6 non-uji (`P01–P06`)**, RF turun menjadi **`0,9639 ± 0,0494`** (jatuh ke `0,8547` pada `P03`) dan dikalahkan oleh tiga model DL: **CNN (`0,9748 ± 0,0333`)**, **Transformer (`0,9722 ± 0,0427`)**, dan **AE (`0,9705 ± 0,0396`)**.
- Selain itu, latensi CPU `RandomForest` (`69–103 ms/klip`) lebih dari **100× lebih lambat** daripada **CNN ONNX (`0,606 ms/klip`)**, sedangkan `RBF-SVM` memang cepat (`4,38 ms`) tetapi akurasi LOPO-nya turun ke `0,9270 ± 0,0629`. Karena itu, **non-DL RF paling tepat menjadi pembanding kuat, sedangkan non-DL deteksi puncak `R1` menjadi modul hitung repetisi** pada purwarupa hibrida B-min (`#27`).

---

## 3. Ringkasan Ablation Hitung Repetisi Non-DL (`R0` vs `R1`, `14` Kondisi Val `P05–P06`)

| Varian | Sinyal & Aturan | MAE Total (`14` Kondisi) | `putar bahu` | `putar leher` | `angkat lengan` | `pergelangan` |
|---|---|---:|---:|---:|---:|---:|
| Asumsi naif `"10 kali"` (ditolak) | Menebak 10 pada semua kondisi | `5,643` | - | - | - | - |
| **`R0` (1 sendi + ambang tetap)** | `-siku_dy`, prominence `0,12`, jarak `8` frame | **`4,214`** | `1,000` | `5,333` | `1,000` | `11,667` |
| **`R1` (Sendi adaptif per kelas)** | Sendi/sudut khusus tiap kelas + median filter + deteksi tahanan | **`1,143`** | **`0,750`** | **`0,667`** | **`0,500`** | **`3,000`** |

**Kesimpulan:** Mengadaptasi pemilihan sendi/sudut berdasarkan hasil klasifikasi latihan (`R1`) memangkas MAE repetisi sebesar **`-72,9%`** dibanding aturan 1 sendi tetap (`R0`) dan membuktikan secara empiris mengapa angka instruksi `10` tidak sah sebagai *ground truth*.

## 4. Reproduksi
```bash
python -m src.pembanding.fitur_sendi_rf --seed 1
python -m src.pembanding.fitur_sendi_rf --seed 2
python -m src.pembanding.fitur_sendi_rf --seed 3
python -m src.tim.hitung_repetisi --acuan data/acuan_hitungan.csv
```
