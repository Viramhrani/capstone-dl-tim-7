# Catatan Pemotong Jendela dan Segmentasi — Tim 7

Modul: `src/protokol/pemotong_jendela.py`  
Pemuat utama: `src/protokol/data.py`  
Pengujian: `tests/test_pemotong_jendela.py` dan `tests/test_protokol_16nov.py`

## Fungsi Utama
1. **`potong_detik_awal(X, detik_awal=1.0, fps=10)`** membuang masa transisi awal sekuens.
2. **`pilih_kondisi_dalam_blok(no_kondisi, posisi_maks_dalam_blok=6)`** memilih 7 kondisi pertama pada setiap blok partisipan (`pos 0..6`, total `56` kondisi dengan deteksi pose `100,0%`) dan membuang 8 kondisi ekor blok (`pos 7`: `#8, #16, #24, #32, #40, #48, #56, #64`) yang jatuh pada jeda ganti partisipan atau terpotong kamera akibat pergeseran waktu `+28` detik.
3. **`buat_jendela_geser(X, panjang_jendela=40, langkah=20)`** memecah jendela bersih `180` frame (`28,0–46,0` s) menjadi klip 4 detik (`40` frame) dengan langkah 2 detik (`20` frame) → `8` klip per kondisi (`448` klip total).
4. **`split_partisipan(X, y, partisipan, ...)`** memisahkan data secara ketat berdasarkan ID partisipan: `P01–P04` latih (`224` klip), `P05–P06` validasi (`112` klip), dan `P07–P08` uji holdout (`112` klip).

## Alasan Keputusan Desain
- **Mengapa 40 frame (4 detik) langkah 20 frame (2 detik)?** Sesuai `tim-07.pdf`, jendela yang lebih pendek cocok untuk klasifikasi jenis latihan (mencakup ~2 siklus gerakan peregangan per klip), memberi jumlah contoh latih memadai (`224` klip `≥ 128` untuk `src/common/baseline.py`), dan memisahkan partisipan secara utuh agar tumpang tindih klip tidak pernah membocorkan data antar split.
- **Evaluasi per kondisi:** Selain metrik per klip dari `src.common.evaluate`, tim melaporkan akurasi per kondisi (voting mayoritas 8 klip dalam satu kondisi) di `reports/analisis_kesalahan.md`.

## Pengujian
```bash
python -m unittest discover -s tests -v
```
