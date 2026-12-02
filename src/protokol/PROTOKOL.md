# Protokol Evaluasi Tim — Tim 7 (Ruang Cerdas 5 Volt)

Protokol ini mengatur pemuatan, pembersihan, pemotongan jendela, dan pemisahan data primer
asli Tim 7 agar seluruh model (CNN, RNN, Transformer, Autoencoder, pembanding non-DL, dan
baseline starter) dibandingkan secara adil dan dapat direproduksi.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Penghitung repetisi peregangan meja kerja: hitung repetisi + klasifikasi 4 latihan (*putar bahu, angkat kedua lengan, putar leher pelan, peregangan pergelangan*) dari urutan pose 10 fps. |
| **Fokus Sprint 1 (`TUGAS`)** | **`klasifikasi` 4 kelas latihan** (`angkat kedua lengan`, `peregangan pergelangan`, `putar bahu`, `putar leher pelan`). **Hitung repetisi ditunda ke Sprint 2** (lihat alasan di bawah). |
| Sumber dataset primer | Arsip Meja 5 Volt Tim 7 sesi **16 November 2026 (`simulasi = false`)**: `tim07/sesi-20261116-155014` (`label.csv`, SHA-256 `8f1d976d3e844460...`) dan `tim07/web-20261116-155020-4dc5` (`19.137` citra `640×480` @ `10 fps`). |
| Representasi masukan | **Pose 33 titik MediaPipe** yang diringkas menjadi **36 fitur biomekanik tubuh atas** (koordinat sendi relatif pusat bahu ter-skala lebar bahu + 12 sudut sendi & orientasi kepala/bahu) disimpan di `data/pose_sesi_16nov.npz` (`7,28 MB`, tanpa menyimpan wajah partisipan). |
| Koreksi geser label (`±28 s`) & pembersihan | Audit visual dan korelasi silang menemukan pergeseran sistematis **`+27,5` s.d. `+28` detik** antara `label.csv` dan kamera. Jendela yang diambil adalah **`28,0–46,0` detik** setelah `t_mulai_host` (`180` frame = `18,0` detik; membuang transisi awal). **8 kondisi ekor blok** (`pos 7` tiap blok: `#8, #16, #24, #32, #40, #48, #56, #64`) dibuang karena jatuh pada jeda ganti partisipan atau terpotong (`#64`); **`56` kondisi bersih** sisanya memiliki **deteksi pose `100,0%`**. |
| Segmentasi klip klasifikasi | Jendela geser **4,0 detik (`40` frame)** dengan langkah **2,0 detik (`20` frame)** → **`8` klip per kondisi** (`448` klip berukuran `[40, 36]`), sesuai panduan `tim-07.pdf` (*jendela lebih pendek untuk klasifikasi jenis latihan*) dan memastikan `n_train = 224 ≥ 128` untuk `src/common/baseline.py`. |
| Satuan pemisahan (`Split`) | **Independen per partisipan** (seluruh klip satu partisipan masuk utuh ke satu lipatan; `0` kebocoran data): **Latih** `P01–P04` (`28` kondisi / `224` klip), **Validasi** `P05–P06` (`14` kondisi / `112` klip), **Uji holdout** `P07–P08` (`14` kondisi / `112` klip). |
| Normalisasi | Z-score per kanal fitur dihitung **hanya dari data latih (`X_train`)**, lalu diterapkan apa adanya ke `X_val` dan `X_test`. |
| Metrik utama Sprint 1 | **`val_macro_f1`** dan **`val_acc`** per klip (ditulis otomatis oleh `src.common.evaluate`), dilengkapi akurasi per kondisi (voting mayoritas 8 klip) dan F1 per jenis latihan di `reports/analisis_kesalahan.md`. |
| Anggaran komputasi | `≤ 20 menit` CPU laptop meja per run per jalur. |
| Evaluasi data uji | **Sekali**, oleh Penjaga Data & Evaluasi, pada sprint terakhir (`--final`). Pada Sprint 1 wajib `n_test = 0`. |
| `data_hash` (split seed 2026) | **`6ba5043ae5c45b7be5631417843f7733`** (dihitung otomatis oleh `src.common.manifest.data_hash(b"split:2026")` dari `data/MANIFEST.json`: `data/label_sesi_16nov.csv` + `data/pose_sesi_16nov.npz`). |

---

## Mengapa Hitung Repetisi Ditunda ke Sprint 2?

1. **Belum tersedia label hitung ulang manual yang terverifikasi (`data/repetisi.csv`):** Sesuai `tim-07.pdf` Bagian 6 (*Kekeliruan yang perlu dihindari*), angka instruksi `10` tidak boleh dipakai mentah-mentah sebagai *ground truth* tanpa menghitung ulang dari citra. Pemeriksaan kurva pose pada Kondisi `#4` (`P06`) juga menunjukkan variasi pola gerakan partisipan (menahan lengan di atas kepala), sehingga hitungan manual oleh dua anggota diperlukan sebagai acuan yang jujur.
2. **Keunggulan data pose 33 titik untuk Sprint 1 dan Sprint 2:** Dengan mengekstrak **pose 33 titik MediaPipe** pada Sprint 1, tugas klasifikasi 4 latihan berjalan langsung di atas **data primer asli 16 November** dengan pemisahan partisipan yang ketat, sekaligus menyiapkan fondasi sudut sendi (`landmarks_200` dan `X_fitur_36`) untuk tugas hitung repetisi, 3 seed, ekspor ONNX, dan pengujian latensi pada Sprint 2.
3. **Alasan tidak memakai `data/peregangan_meja.npz` lama:** Audit tanggal berkas menunjukkan `peregangan_meja.npz` dibuat pada `1 November 2026` (15 hari sebelum sesi rekaman meja `16 November 2026`). Oleh karena itu, berkas tersebut tidak lagi digunakan dalam `data/MANIFEST.json` dan digantikan sepenuhnya oleh data primer asli sesi 16 November.
