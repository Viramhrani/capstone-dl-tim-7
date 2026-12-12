# Status Demo Sprint 2, Uji Purwarupa, & Persiapan Wawancara — Tim 7

> **KLARIFIKASI RESMI WORKBENCH ITERA (Sprint 2):**  
> Berdasarkan spanduk Papan Tim Sprint 2 (`Demo Sprint: belum ada (tidak wajib)`), tab `Log Sprint`, halaman `Panduan`, `Aturan & Ketentuan`, serta deskripsi resmi kartu `#28` dan `#29`:  
> **Sprint 2 TIDAK WAJIB mengunggah video Demo Sprint.**

---

## 1. Pengganti Demo di Sprint 2 (Wajib Sesuai Instruksi Resmi)

Sebagai pengganti video Demo Sprint, Sprint 2 mewajibkan dua bukti demonstrasi yang dapat diverifikasi langsung oleh pembimbing dan publik:

1. **Purwarupa B-min (`#27` — Arya Muda Siregar, `123450063`):**
   - Artefak inferensi siap pakai di folder `purwarupa/`:
     - `purwarupa/model_klasifikasi.onnx` + `purwarupa/normalisasi.json`
     - `purwarupa/inferensi.py` (gabungan klasifikasi ONNX + penghitung repetisi sudut pose `src/tim/hitung_repetisi.py`)
   - Ukuran berkas (KB) dan latensi CPU satu klip (ms) — termasuk catatan jujur *bottleneck* ekstraksi MediaPipe Pose per frame — tercatat di `README.md` dan `reports/tim.md`.
   - **5 contoh inferensi nyata** dari data validasi `P05–P06` (**tanpa wajah partisipan** dan **tanpa menyentuh holdout `P07–P08`**) ditampilkan sebagai tabel `prediksi kelas + hitungan repetisi vs acuan` langsung di `README.md`.
2. **Draf Portofolio Reproduktif (`#28` — Integrator Salsabila `123450070` & Koordinator Vira `122450129`):**
   - Repo GitHub publik dirapikan (`main` memuat seluruh PR Sprint 2 anggota, bebas berkas sementara/dataset mentah/wajah).
   - `README.md` berfungsi sebagai halaman depan (*Ikhtisar*) di `https://sd.itera.ac.id/portofolio/` dengan bagian **`Cara menjalankan ulang`** yang diuji pada **klon bersih**.
   - Status dibiarkan **draf** sampai pembimbing meninjau.

---

## 2. Panduan Uji Purwarupa Meja 5 Volt (Terjadwal di Kartu Kasus Tim: `Rab 9 Des 2026, 09.30–10.00 WIB`)

*(Konfirmasikan kehadiran & jadwal dengan pengelola meja **Pak Ardika** sebelum hari H.)*

1. Pastikan lingkungan Python terpasang (`pip install -r requirements.txt`) dan `data/pose_sesi_16nov.npz` + `data/label_sesi_16nov.csv` tersedia di laptop uji.
2. Jalankan verifikasi cepat sebelum demonstrasi langsung:
   ```bash
   python -m src.protokol.mutu
   python -m pytest -q
   python purwarupa/inferensi.py --kondisi 3 6 43 45 47
   ```
3. Tunjukkan kepada pembimbing/pengelola meja:
   - Kecepatan inferensi model ONNX (`< 1 ms/klip`) + hitung repetisi R1 (`< 1 ms`) beserta transparansi biaya CPU MediaPipe Pose (`~138,7 ms/frame` pada `640×480`, sehingga *streaming* laptop disarankan pada `5 fps`).
   - Privasi terjaga penuh: tampilan hanya menampilkan kerangka pose / sinyal sudut sendi tanpa menyimpan citra wajah partisipan.

---

## 3. Persiapan Wawancara Tim B1 (`13 Des – 19 Des 2026 WIB`)

- Format resmi Workbench: **`10 menit per anggota + 10 menit tim`**, layar dan audio direkam (pengali nilai individu `×1,0` / `×0,7` / `×0,3`).
- Setiap anggota wajib mampu menjelaskan langsung komponen miliknya tanpa membaca naskah:
  - **Vira (`122450129`):** Mengapa `BatchNorm1d` gagal di `#47` (lonjakan z-score `bahu_L_dx/bahu_R_dx = 171,76`) dan mengapa `GroupNorm(8) + clamp(±10)` menyelesaikannya, hasil ablation dilation/fitur, serta koordinasi `reports/tim.md` & `AI_LOG.md`.
  - **Arya (`123450063`):** Perbedaan Bi-GRU vs Uni-GRU dan `mean+max` vs `h_last`, serta arsitektur purwarupa hibrida B-min ONNX + `hitung_repetisi.py` (ukuran KB, latensi CPU, dan bottleneck MediaPipe).
  - **Salsabila (`123450070`):** Desain *Patchify* (`patch=5` vs `1` vs `10`, `SinPE` vs `NoPE`), pembanding non-DL (`RF` vs `RBF-SVM` dan subset fitur), integrasi `run_all.py --seeds 1 2 3`, serta uji klon bersih & draf Portofolio.
  - **Monica (`123450073`):** Protokol `L2` (`A0` vs `A1` korelasi `-0,0086 → +0,7993`), uji `pytest` anti-kebocoran, penyegelan holdout `P07–P08` (`n_test = 0`), acuan hitungan repetisi (`data/acuan_hitungan.csv`), serta perbaikan `GroupNorm` & bobot rekonstruksi pada Autoencoder.
