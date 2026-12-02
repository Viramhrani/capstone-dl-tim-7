# Naskah Demo Sprint 1 — Tim 7 (Ruang Cerdas 5 Volt)

**Diperbarui:** 30 November 2026  
**Durasi target:** 6–8 menit *(batas maksimum Workbench: 10 menit, format MP4/WebM ≤ 50 MB atau tautan terbuka)*  
**Batas unggah Workbench:** **7 Desember 2026, pukul 23.59 WIB** *(dapat menimpa demo sebelumnya sebelum batas tutup)*  
**Penanggung Jawab Rekam & Reproduksi (`#11`):** Arya Muda Siregar (`123450063`)  
**Kolaborator Narasi, Integrasi & Unggah (`#3`, `#8`):** Vira Putri Maharani (`122450129`) & Salsabila Putri Maharani (`123450070`)  
**Penjaga Data (`#4`, `#5`):** Monica Patricia Tanjung (`123450073`)

> **ATURAN PRIVASI WAJIB:**  
> **DILARANG menampilkan foto/video wajah partisipan maupun daftar nama asli partisipan (`P01–P08`)** di layar rekaman Demo Sprint 1. Tampilkan hanya terminal, kode, berkas CSV/JSON, grafik/tabel hasil, dan `reports/*.md`.

> **Urutan wajib kartu `#11` Workbench:**  
> **Data meja 16 Nov → Pemotong & Protokol (`periksa_data` + `unittest`) → Setiap jalur (4 DL + non-DL + baseline) → Tabel komparasi (`run_all.py`) & analisis kesalahan (`#47`)**

---

## Alur Demo (6–8 Menit)

### 0. Pembuka (30 detik)
- Perkenalkan **Tim 7 (Ruang Cerdas 5 Volt)**, pembimbing **Ahmad Luky Ramdani**, pengelola meja **Pak Ardika**, serta pembagian 4 jalur (sesuai Kontrak Tim Workbench):
  - Vira (`122450129`) — **CNN 1D Multi-Dilation** & Koordinator Tim
  - Arya (`123450063`) — **RNN 1-Layer Bi-GRU** & Reproduksi Demo
  - Salsabila (`123450070`) — **Patchify Pre-Norm Transformer** & Analis Utama/Integrator
  - Monica (`123450073`) — **Temporal Conv1d Autoencoder** & Penjaga Data
- Jelaskan fokus **Sprint 1 (Pilihan A)**: klasifikasi 4 latihan peregangan pada **data primer asli sesi Meja 5 Volt 16 November 2026** menggunakan fitur pose 33 titik MediaPipe tanpa wajah (`36` fitur biomekanik), sementara **hitung repetisi (`data/repetisi.csv`)** dijadwalkan untuk Sprint 2 dengan alasan ilmiah tertulis di `src/protokol/PROTOKOL.md`.

### 1. Data Meja 16 November & Pemeriksaan Mutu (1,5 menit)
Tunjukkan `data/MANIFEST.json` dan `src/protokol/PROTOKOL.md`, lalu jalankan di terminal:
```bash
python -m src.protokol.periksa_data
```
Poin penting yang dijelaskan:
- Data berasal dari arsip primer asli **16 Nov 2026 (`simulasi = false`)**: `label.csv` (`64` kondisi) + `19.137` foto `640×480 @ 10 fps` diekstrak baca-saja ke `data/pose_sesi_16nov.npz` (`7,28 MB`, tanpa menyimpan citra wajah).
- Audit menemukan pergeseran waktu sistematis **`~+28 detik`** → diambil jendela bersih **`28,0–46,0 detik` (`180` frame)** dan membuang 8 kondisi ekor blok (`#8, #16, ..., #64`), sehingga **`56` kondisi tersisa memiliki deteksi pose `100,0%`**.
- Klip 4 detik (`40` frame) langkah 2 detik (`20` frame) menghasilkan **`448` klip `[40, 36]`** dengan split ketat per partisipan: Latih `P01–P04` (`224` klip), Validasi `P05–P06` (`112` klip / `14` kondisi), Uji holdout `P07–P08` (`112` klip — **tersegel di Sprint 1, `n_test = 0`**).
- Tunjukkan output `LULUS=True` dan `data_hash = 6ba5043ae5c45b7be5631417843f7733`.

### 2. Pemotong Jendela, Uji Asap, dan Unit Test (1 menit)
Jalankan di terminal:
```bash
python -m unittest discover -s tests -v
python models/122450129/uji_simulasi.py
```
Poin yang dijelaskan:
- **20/20 unit test PASS** (`test_pemotong_jendela.py`, `test_protokol_16nov.py`, `test_pembanding_rf.py`, `test_pembanding_puncak.py`) membuktikan bebas *data leakage*, normalisasi hanya dari data latih, dan `data_hash` konsisten.
- Uji asap simulasi CNN (`uji_simulasi.py`) **PASS** (`val_macro_f1 = 1,0000`) tanpa menyentuh data asli.

### 3. Reproduksi Satu Perintah (`python run_all.py --seeds 1`) (2,5 menit)
Jalankan:
```bash
python run_all.py --seeds 1
```
*(Seluruh 6 jalur selesai hanya dalam ~3 menit di CPU laptop, bebas warning!)* Sambil berjalan, jelaskan ringkas arsitektur tiap jalur:
- **Baseline Starter (`src.common.baseline`):** MLP rata-rata starter (tidak diubah).
- **Pembanding Non-DL (`src.pembanding.fitur_sendi_rf`):** 5 statistik biomekanik × 36 fitur (`180` fitur) + Random Forest 200 pohon.
- **CNN (`122450129` — Vira):** 3 blok `Conv1d` multi-dilation `(1,2,4)` + dual pooling (`45.636` param, `9,31 ms`).
- **RNN (`123450063` — Arya):** 1 lapis Bi-GRU (`48`/arah) + `LayerNorm` + mean/max pooling (`37.572` param, `15,84 ms`).
- **Transformer (`123450070` — Salsabila):** *Patchify* 5 frame (`8` token) + 1 lapis `Pre-Norm` Encoder (`4` head) (`32.692` param, **`3,06 ms`**).
- **Autoencoder (`123450073` — Monica):** Conv1d encoder–decoder *denoising* (`latent=12`, bobot MSE `0,3`) + kepala klasifikasi (**`11.932` param**, `14,29 ms`).

### 4. Tabel Komparasi & Analisis Kesalahan Nyata (1,5 menit)
Buka **`reports/hasil_komparasi.md`** dan **`reports/analisis_kesalahan.md`** di layar:

| Model / Anggota | Jalur | Val Macro-F1 | Val Acc | Voting Kondisi (14) | Parameter / Simpul | Latensi (ms) |
|---|---|---:|---:|---:|---:|---:|
| Baseline Starter (MLP) | `baseline` | 0,8848 | 0,8839 | 14/14 (1,0000) | - | - |
| Pembanding Non-DL (RF) | `non-dl-rf` | 0,9726 | 0,9732 | 14/14 (1,0000) | 3.266 simpul | 184,18 |
| Vira (`122450129`) | `cnn` | 0,9359 | 0,9375 | 13/14 (0,9286) | 45.636 | 9,31 |
| Arya (`123450063`) | `rnn` | 0,9805 | 0,9821 | 14/14 (1,0000) | 37.572 | 15,84 |
| **Salsabila (`123450070`)** | **`trf`** | **0,9819** | **0,9821** | **14/14 (1,0000)** | 32.692 | **3,06** |
| Monica (`123450073`) | `ae` | 0,9250 | 0,9286 | 13/14 (0,9286) | **11.932** | 14,29 |

Soroti 3 temuan kunci:
1. Semua 4 model DL mengalahkan `baseline` (`0,8848`), dan `TRF` + `RNN` juga melampaui non-DL `RF` (`0,9726`).
2. `RandomForest` berlatensi **`184,18 ms/klip`** (> batas *real-time* `100 ms`), sedangkan `Transformer` hanya **`3,06 ms/klip`** (~60× lebih cepat).
3. Analisis kesalahan Kondisi **`#47` (`P05`, `putar leher pelan`)**: lonjakan z-score fitur bahu `bahu_L_dx/bahu_R_dx` hingga `171,76` membuat `BatchNorm1d` (CNN & AE) meleset 1 kondisi, sedangkan `LayerNorm` (RNN & Transformer) tetap benar `14/14`.

### 5. Penutup & Rencana Sprint 2 (30 detik)
- Rangkum status integritas (`src/common/` 0 baris diubah, `data_hash` seragam, `n_test = 0`, `requirements.txt` terkunci `==`, `AI_LOG.md` jujur).
- Sampaikan fokus Sprint 2: hitung repetisi `data/repetisi.csv` (`#6`), 3 seed + minimal 2 ablasi (termasuk perbaikan `BatchNorm → GroupNorm/LayerNorm`), ekspor ONNX, dan evaluasi akhir holdout `P07–P08` sekali (`--final`).

---

## Checklist Wajib Sebelum Merekam & Mengunggah
- [ ] Seluruh PR 4 anggota sudah di-merge ke `main` dan `python run_all.py --seeds 1` lulus di `main`.
- [ ] Seluruh 4 anggota lulus *Periksa artefak* di DSWorkbench (`metrics.json` cocok `HEAD`).
- [ ] **TIDAK ADA foto/video wajah partisipan, nama asli partisipan, token, atau sandi di layar.**
- [ ] Font terminal besar & terbaca jelas; durasi `≤ 10 menit`, berkas `≤ 50 MB` atau tautan terbuka tanpa minta izin.
- [ ] Diunggah di tombol **Kirim demo** Workbench sebelum **`7 Desember 2026, pukul 23.59 WIB`**.
