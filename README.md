# Capstone Deep Learning — Tim 7 (Ruang Cerdas 5 Volt)

**Kasus Tim 7:** *Penghitung repetisi peregangan meja kerja* (Program Studi Sains Data ITERA, Data Science Workbench).  
**Pembimbing:** Ahmad Luky Ramdani · **Pengelola Meja:** Pak Ardika  
**Repositori:** https://github.com/Viramhrani/capstone-dl-tim-7  

Sistem ini memanfaatkan urutan **pose 33 titik MediaPipe** yang diekstrak dari rekaman kamera **Meja 5 Volt (sesi primer asli 16 November 2026, `10 fps`)** lalu diringkas menjadi **36 fitur biomekanik tubuh atas** (koordinat sendi relatif pusat bahu & 12 sudut sendi/orientasi kepala—**tanpa menyimpan wajah partisipan**).  
Pada **Sprint 1**, tim menetapkan tugas **`klasifikasi` 4 latihan peregangan** (*angkat kedua lengan, peregangan pergelangan, putar bahu, putar leher pelan*) pada data primer asli 16 November, sementara **hitung repetisi (`data/repetisi.csv`)** disiapkan untuk **Sprint 2** dengan justifikasi tertulis pada `src/protokol/PROTOKOL.md`.

---

## Anggota Tim dan Pembagian Jalur

| Anggota | NIM | Jalur Model | Tugas Sampingan |
|---|---|---|---|
| Vira Putri Maharani | `122450129` | **CNN** (1D Temporal Multi-Dilation) | Koordinator Tim |
| Arya Muda Siregar | `123450063` | **RNN** (1-Layer Bidirectional GRU) | Reproduksi Demo |
| Salsabila Putri Maharani | `123450070` | **Transformer** (Patchify Pre-Norm Encoder) | Analis Utama & Integrator |
| Monica Patricia Tanjung | `123450073` | **Autoencoder** (Conv1d Denoising AE + Kepala Klasifikasi) | Penjaga Data & Evaluasi |

---

## Struktur Repositori

```text
src/common/            milik starter — JANGAN diubah (evaluate, split, manifest, baseline)
src/protokol/          protokol beku Tim 7: data.py, pemotong_jendela.py, periksa_data.py,
                       ekstrak_pose.py, analisis_kesalahan.py, PROTOKOL.md
src/pembanding/        pembanding non-DL: fitur_sendi_rf.py (Sprint 1), puncak_sudut.py (persiapan Sprint 2)
data/                  dataset lokal (tidak di-commit kecuali data/MANIFEST.json & catatan sesi)
models/<nim>/          kode model dan catatan per anggota (run.py, catatan.md)
results/<nim>/         luaran penilai baku: metrics.json, pred_val.npy, training_log.json
reports/               reports/tim.md (6 bagian), reports/hasil_komparasi.md,
                       reports/analisis_kesalahan.md, reports/pemeriksaan_data.md,
                       reports/individu/<nim>.md (masing-masing <= 1.200 kata)
tests/                 unit test protokol, pemotong jendela, dan pembanding non-DL (20 test)
AI_LOG.md              catatan pemakaian AI tim yang jujur
run_all.py             satu perintah reproduksi penuh seluruh pembanding & 4 model tim
```

---

## Cara Reproduksi (Satu Perintah)

### 1. Pasang Lingkungan Python (Versi Terkunci)

Direkomendasikan Python `3.11`:

```bash
pip install -r requirements.txt
```

*(Jika memasang PyTorch CPU-only di Windows/Linux tanpa GPU CUDA, tambahkan `--extra-index-url https://download.pytorch.org/whl/cpu`.)*

### 2. Siapkan Data Primer 16 November di `data/`

Folder foto mentah (`19.137` berkas `.jpg`) dan berkas `.npz` tidak di-commit ke GitHub demi privasi partisipan dan ukuran repo. Ada dua cara menyiapkan `data/`:

- **Cara cepat (untuk anggota tim/penilai):** salin dua berkas yang terdaftar pada `data/MANIFEST.json` ke folder `data/`:
  - `data/label_sesi_16nov.csv` (salinan identik `label.csv` dari arsip `tim07/sesi-20261116-155014`)
  - `data/pose_sesi_16nov.npz` (`7,28 MB`, fitur pose 33 titik tanpa wajah partisipan)
- **Cara ekstrak ulang dari arsip mentah Meja 5 Volt (baca-saja):**
  ```bash
  python -m src.protokol.ekstrak_pose \
    --sesi-dir "<path>/tim07_sesi-20261116-155014/sesi-20261116-155014" \
    --web-dir "<path>/tim07_web-20261116-155020-4dc5" \
    --model "<path>/pose_landmarker_lite.task" \
    --out data/pose_sesi_16nov.npz
  ```

### 3. Verifikasi Mutu Data dan Unit Test

```bash
python -m src.protokol.periksa_data
python -m unittest discover -s tests -v
python models/122450129/uji_simulasi.py
```

### 4. Jalankan Reproduksi Penuh Seluruh Model & Rakit Komparasi

```bash
python run_all.py --seeds 1
```

Perintah tunggal `python run_all.py --seeds 1` akan menjalankan secara otomatis:
1. `src.common.baseline` (MLP starter dosen)
2. `src.pembanding.fitur_sendi_rf` (pembanding non-DL Random Forest 180 fitur biomekanik)
3. Keempat model deep learning (`models/122450129/run.py`, `123450063`, `123450070`, `123450073`)
4. `src.protokol.analisis_kesalahan` → menghasilkan `reports/analisis_kesalahan.md`
5. Perakitan tabel utama → menghasilkan `reports/hasil_komparasi.md`

Untuk menjalankan satu anggota saja:
```bash
python models/<nim>/run.py --seed 1
```

---

## Ringkasan Protokol Evaluasi & Integritas

- **Koreksi geser label:** Mengambil jendela bersih **`28,0–46,0 detik`** (`180` frame) pasca `t_mulai_host` untuk mengompensasi pergeseran sistematis `~+28 detik` dan membuang 8 kondisi ekor blok (`#8, #16, #24, #32, #40, #48, #56, #64`), menyisakan **56 kondisi dengan deteksi pose `100,0%`**.
- **Segmentasi klip:** Jendela geser **4,0 detik (`40` frame)** langkah **2,0 detik (`20` frame)** → **`448` klip `[40, 36]`**.
- **Split bebas kebocoran (per partisipan):** Latih `P01–P04` (`224` klip), Validasi `P05–P06` (`112` klip / `14` kondisi), Uji holdout `P07–P08` (`112` klip — **tersegel pada Sprint 1, `n_test = 0`**).
- **Normalisasi:** Z-score per kanal dihitung **hanya dari `X_train`**.
- **`data_hash` resmi (seed split 2026):** `6ba5043ae5c45b7be5631417843f7733` (identik pada seluruh `results/*/metrics.json`).
- **Anggaran komputasi:** Seluruh jalur selesai `< 2 menit` pada CPU laptop (`<< 20 menit`).

Lisensi: MIT.
