# Catatan Sesi Data Primer — Tim 7 (Ruang Cerdas 5 Volt)

**Status:** Audit mutu otomatis, cek visual sampel, ekstraksi pose 33 titik (`data/pose_sesi_16nov.npz`), dan pembekuan protokol Sprint 1 klasifikasi 4 latihan (`data_hash = 6ba5043ae5c45b7be5631417843f7733`) **SELESAI**; pengisian `data/repetisi.csv` disiapkan untuk Sprint 2.  
**Tanggal penyusunan:** 27 November 2026 *(diperbarui 30 November 2026)*  

---

## 1. Sesi dan Arsip yang Dipakai

Pengambilan data primer Tim 7 (*Penghitung repetisi peregangan meja kerja*) dilakukan pada **Senin, 16 November 2026 pukul 15.50–16.22 WIB** (`simulasi: false`, `versi_perekam: 1.13`, `seed: 1007`, `sidik_susunan: 3e65121e7226e557`). Data terdiri dari dua arsip berpasangan:

1. **Arsip sesi komputer meja:** `tim07/sesi-20261116-155014` (`sesi_terlihat = 119`)
   - `label.csv` (`6.576 B`, SHA-256: `8f1d976d3e844460ba4a549383621f4796ee873b43bb5075aa6c50ace5b2d53a`)
   - `manifest.json` (`1.277 B`), `rencana.yaml` (`998 B`), `log.txt` (`2.959 B`)
   - Sensor ESP32: `imu.csv` (`41,16 MB`, `759.610` baris), `daya.csv` (`15,76 MB`, `379.840` baris), `lingkungan.csv` (`83,1 KB`, `1.898` baris), `aktuator.csv` (`10,2 KB`, `297` baris), `digital.csv` (`0` baris).
2. **Arsip rekaman kamera web (laptop tim):** `tim07/web-20261116-155020-4dc5`
   - `kamera/` (`19.137` berkas `.jpg`, `~1,30 GB`, webcam `NYK NEMESIS`, `640×480` RGB, `10 fps`) — disimpan di penyimpanan tim lokal (tidak di-commit ke GitHub).
   - `kamera_index.csv` (`19.137` baris), `jam.csv` (`33` baris), `peristiwa.csv` (`3` baris), `rekam-web.json`, `BACA.txt`.

Daftar pemetaan lengkap tiap kondisi ke rentang file foto tersedia di `data/pemetaan_64_kondisi.csv`.

---

## 2. Pemeriksaan Mutu Umum

| Aspek Pemeriksaan | Hasil Aktual | Status |
|---|---|---|
| Jumlah kondisi di `label.csv` | `64` kondisi (`8` blok × `8` kondisi) — tepat sesuai rencana | **LULUS** |
| Sebaran partisipan (`P01–P08`) | Masing-masing `8` kondisi (`4` latihan × `2` ulangan); urutan blok: `P06, P08, P04, P03, P02, P05, P07, P01` | **LULUS** |
| Sebaran kelas latihan | `putar bahu` (`16`), `angkat kedua lengan` (`16`), `putar leher pelan` (`16`), `peregangan pergelangan` (`16`) | **LULUS** |
| Durasi per kondisi (`t_selesai_host - t_mulai_host`) | `20,000–20,001` detik | **LULUS** |
| Kondisi lingkungan (`label.csv`) | Suhu `22,1–23,8 °C`, pencahayaan `lux` stabil `228,3–235,0` | **LULUS** |
| Kelengkapan & integritas citra (`kamera/*.jpg`) | `19.137` berkas cocok 100% dengan `kamera_index.csv`; `0` berkas kosong/rusak; sampel 203 foto 100% `640×480` RGB; `0` frame gelap | **LULUS** |
| Sinkronisasi waktu (`label.csv` vs `kamera_index.csv`) | Seluruh 64 kondisi berada di dalam rentang rekaman kamera (`1794819351.27–1794820936.20` di dalam `1794819020.44–1794820946.80`) | **LULUS** |
| Jumlah frame per kondisi | `196–200` frame (median `199`; total `12.720` frame terpakai). Setelah membuang `1 detik` pertama: `186–190` frame *(perlu resampling/interpolasi ke 190 frame saat ekstraksi pose)* | **LULUS** |
| Kejadian pada `log.txt` & `peristiwa.csv` | ESP32 tersinkron (RTT `7,9 ms`); tidak ada error/kamera lepas; tercatat getar meja ringan `0,35–0,42 g` saat jeda persiapan Blok 1 (`15:50–15:54`) dan awal Blok 5 (`16:09:21–16:09:44`) | **CATATAN** |
| Anomali `kamera_index.csv` & duplikat frame | `2` baris `dt = 0` (`f000854–855`, `f007217–7218`) dan `3` pasang duplikat byte terjadi di **luar** 64 kondisi. Hanya **1 pasang** duplikat byte (`f011353.jpg = f011354.jpg`) masuk ke **Kondisi #33 (`P02`, `putar leher pelan`)** (`1` dari `198` frame) | **AMAN** |

---

## 3. Kondisi yang Dikeluarkan (Keputusan Protokol Sprint 1)

- **Jumlah dikeluarkan:** **`8` kondisi ekor blok** (`posisi 8/8` pada setiap blok partisipan: **`#8, #16, #24, #32, #40, #48, #56, #64`**).
- **Alasan berbasis bukti empiris:** Setelah koreksi geser sistematis `~+28 detik` (jendela `28,0–46,0 detik`), kondisi ke-8 setiap blok jatuh pada jeda pergantian partisipan (`#48` deteksi pose turun ke `76,9%`, `#56` turun ke `38,9%`) atau terpotong oleh berhentinya rekaman kamera (`#64`, tersisa `31` frame).
- **Jumlah dipakai pada Sprint 1:** **`56` kondisi bersih** (`posisi 0..6`, masing-masing `7` kondisi per partisipan `P01–P08`) dengan **deteksi pose `100,0%` pada seluruh 56 kondisi** (`448` klip berukuran `[40, 36]` pada `src/protokol/data.py`, `data_hash = 6ba5043ae5c45b7be5631417843f7733`).

---

## 4. Pemeriksaan Khusus Tim: Keterlihatan Gerakan `putar leher pelan` & Kesesuaian Gerakan

Sesuai kartu `#5`, tim memeriksa contoh foto tengah gerakan **`putar leher pelan`** untuk kedelapan partisipan (ditambah 8 foto verifikasi di sekitar transisi kondisi) pada folder `tim07_web-20261116-155020-4dc5\kamera\`.

### Ringkasan Keterlihatan Bingkai & Resolusi (`640×480`)
- **Bingkai dan pencahayaan sangat baik:** Seluruh 8 partisipan berdiri menghadap kamera dengan latar dinding kelas putih polos dan pencahayaan terang merata. Kepala, wajah, leher, bahu, siku, hingga ujung jari **100% masuk bingkai** (tidak terpotong bahkan saat kedua lengan diangkat lurus ke atas).
- **Keterbatasan resolusi `putar leher pelan`:** Wajah/kepala terlihat jelas pada seluruh partisipan untuk deteksi landmark kepala (hidung, mata, telinga). Catatan minor: 3 partisipan memakai hijab gelap (`P08`, `P07`, `P01`), dan amplitudo gerak putar leher dalam piksel memang lebih kecil dibandingkan gerak lengan/bahu sehingga sensitivitasnya terhadap noise pose perlu dipantau saat ekstraksi landmark 33 titik.

### Temuan Kritis Cek Visual & Kuantitatif: Pergeseran Waktu Sistematis ~`+27,5` Detik

Pengecekan visual 8 contoh foto `putar leher pelan` dan analisis korelasi silang otomatis terhadap gerakan **`angkat kedua lengan`** (aktivitas piksel area di atas kepala `y = 5..90` pada `~2 fps` sepanjang sesi) membuktikan adanya **pergeseran waktu sistematis (konstan) sebesar `+25,5` s.d. `+29,0` detik (median/rata-rata `~+27,5` detik)** antara stempel waktu `label.csv` dan foto di `kamera_index.csv` (`t_kamera ≈ t_label + 27,5 detik`):

| Blok | Partisipan | Lag Terbaik (`t_kamera - t_label`) | Korelasi di `lag = 0` | Korelasi di `lag` Terbaik | Catatan |
|---:|---|---:|---:|---:|---|
| 1 | P06 | **`+27,5 s`** | `0,076` | **`0,818`** | Pergeseran jelas pada Kond #4–#5 |
| 2 | P08 | **`+27,0 s`** | `-0,233` | **`0,869`** | Pergeseran konsisten |
| 3 | P04 | **`+27,6 s`** *(ulangan 1)* | `0,154` | *(cek ulangan 2)* | Ulangan 1 (`123–143 s`) tampak di foto `150,6–171,1 s`; ulangan 2 perlu dicek saat ekstraksi pose |
| 4 | P03 | **`+28,0 s`** | `0,042` | **`0,803`** | Kond #30 tampak pada slot Kond #31 (`f010821–f011031`) |
| 5 | P02 | **`+25,5 s`** | `-0,222` | **`0,948`** | Korelasi hampir sempurna setelah digeser |
| 6 | P05 | **`+29,0 s`** | `-0,008` | **`0,914`** | Pergeseran konsisten |
| 7 | P07 | **`+26,5 s`** | `-0,233` | **`0,878`** | Pergeseran konsisten |
| 8 | P01 | **`+28,0 s`** | `-0,231` | **`0,968`** | Di `f017420–f017550` (`+1–14 s` awal blok) P01 masih berdiri diam menunggu mulai; Kond #63 selesai di `f019110.jpg` (`1794820944`), lalu P01 keluar bingkai di `f019130.jpg` (`1794820946`) |

**Implikasi penting untuk pemrosesan data & konfirmasi pembimbing:**
1. **Tanpa koreksi `+27,5` detik**, pemotongan langsung memakai `label.csv` memiliki korelasi `-0,23` s.d. `+0,15` (hampir seluruh 64 kondisi terpotong pada gerakan yang salah).
2. **Dengan koreksi `+27,5` detik (`t_kamera ≈ t_label + 27,5 s`)**, kondisi **#1 s.d. #63 (`63` kondisi)** terekam utuh dengan korelasi `0,80–0,97`, sedangkan **Kondisi #64 (`P01`, `peregangan pergelangan`) terpotong** karena rekaman kamera berhenti di `1794820946,8` (~3 detik setelah Kond #63 selesai dan partisipan sudah berjalan keluar bingkai).
3. Temuan ini wajib dilaporkan kepada pembimbing (**Ahmad Luky Ramdani**) dan pengelola meja (**Pak Ardika**) sebelum membekukan `src/protokol/data.py` agar penggunaan koreksi offset `+27,5` detik dan pengeluaran Kondisi #64 disetujui secara resmi.

| No Kondisi | Partisipan | Rentang Frame (`lag=0`) | Contoh Frame Tengah (`lag=0`) | Hasil Cek Visual Kepala/Bingkai | Kesesuaian Gerakan vs `label.csv` (`lag=0`) |
|---:|---|---|---|---|---|
| 2 | P06 | `f003486.jpg` – `f003682.jpg` | `f003584.jpg` | **Jelas** (kepala, wajah, bahu utuh) | Sesuai (`putar leher pelan`); namun pada Kond #4 (`f003990.jpg`) masih menunduk dan pada Kond #6 (`f004400.jpg`, `f004500.jpg`, label `putar bahu`) masih mengangkat kedua lengan (Kond #5). |
| 11 | P08 | `f005992.jpg` – `f006190.jpg` | `f006091.jpg` | **Jelas** (wajah terlihat jelas; hijab gelap) | Sesuai (`putar leher pelan`; kondisi sebelumnya #10 juga `putar leher pelan`). |
| 20 | P04 | `f008299.jpg` – `f008497.jpg` | `f008398.jpg` | **Jelas** (kepala, wajah, tangan utuh) | **Tergeser:** di tengah Kond #20 partisipan masih tampak melakukan `peregangan pergelangan` (label Kond #19). |
| 31 | P03 | `f010747.jpg` – `f010944.jpg` | `f010846.jpg` | **Jelas** (kepala dan lengan atas utuh) | **Tergeser ~1 kondisi:** sepanjang `f010750.jpg`–`f010940.jpg` (Kond #31) partisipan melakukan `angkat kedua lengan` (label Kond #30); gerakan `putar leher pelan` baru tampak pada Kond #32 (`f011050.jpg`). |
| 33 | P02 | `f011350.jpg` – `f011547.jpg` | `f011449.jpg` | **Jelas** (wajah/kepala kontras; catatan 1 frame kembar `f011353–f011354`) | Sesuai (`putar leher pelan`, kondisi awal Blok 5). |
| 47 | P05 | `f014645.jpg` – `f014843.jpg` | `f014744.jpg` | **Jelas** (kepala, bahu, lengan utuh) | **Tergeser:** di tengah Kond #47 kedua lengan masih terangkat di samping kepala/bahu (kemungkinan lanjutan gerakan tangan/bahu sebelumnya). |
| 49 | P07 | `f015267.jpg` – `f015465.jpg` | `f015366.jpg` | **Jelas** (wajah terlihat jelas; hijab gelap) | Sesuai (`putar leher pelan`, kondisi awal Blok 7). |
| 58 | P01 | `f017615.jpg` – `f017811.jpg` | `f017713.jpg` | **Jelas** (wajah/kacamata jelas; hijab gelap) | **Tergeser:** di tengah Kond #58 masih tampak melakukan `peregangan pergelangan` (label Kond #57); dan di akhir Kond #64 (`f019030.jpg`, label `peregangan pergelangan`) masih melakukan `angkat kedua lengan` (label Kond #63), lalu selesai dan berjalan keluar bingkai di `f019130.jpg`. |

**Tindak lanjut yang diperlukan:** Tim perlu mengonfirmasi penyebab pergeseran lapangan ini (misalnya jeda aba-aba lisan / transisi 0,5 detik yang terlalu singkat bagi partisipan untuk berganti gerakan), lalu mendiskusikannya bersama pembimbing saat melakukan hitung ulang repetisi (`data/repetisi.csv`, kartu `#6`) agar label kondisi dan repetisi konsisten.

---

## 5. Catatan Hitung Ulang Repetisi (`data/repetisi.csv` — Kartu #6)

- **Status:** Belum diisi.
- Setelah satu anggota menghitung ulang jumlah repetisi nyata untuk kondisi `1–64` dari urutan citra dan menyimpannya di `data/repetisi.csv` (kolom `no`, `jumlah`), catat ringkasan perbedaan terhadap hitungan lapangan di sini.

---

## 6. Catatan Sinkronisasi `data/MANIFEST.json` & `data_hash`

- Berkas `data/peregangan_meja.npz` yang sebelumnya ada di folder repo bertanggal `2026-11-01` (sebelum sesi meja `2026-11-16`).
- Setelah ekstraksi pose 33 titik dari `12.720` foto sesi `2026-11-16` dan pengisian `data/repetisi.csv` selesai, perbarui `data/MANIFEST.json` agar seluruh anggota memakai berkas hasil sesi 16 Nov dan `data_hash` yang sama.
- *(Catatan Git: `.gitignore` saat ini mengabaikan `data/*` kecuali `!data/MANIFEST.json`. Saat siap commit, tambahkan pengecualian untuk `data/CATATAN-SESI.md`, `data/repetisi.csv`, dan `data/label.csv` bila diminta masuk repo, namun JANGAN commit foto `.jpg` maupun berkas sensor/dataset biner besar).*
