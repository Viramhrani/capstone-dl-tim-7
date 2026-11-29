# Catatan Pemotong Jendela dan Segmentasi — Tim 7

Modul: `src/protokol/pemotong_jendela.py`  
Pengujian: `tests/test_pemotong_jendela.py`

## Fungsi
1. **`potong_detik_awal(X, detik_awal=1.0, fps=10)`** membuang 10 frame pertama dari setiap sekuens. Ini sama dengan aturan trimming pada `src/protokol/data.py`; 1 detik awal berisi transisi partisipan menuju posisi dan isyarat mulai.
2. **`buat_jendela_geser(X, panjang_jendela=50, langkah=25)`** memecah sekuens menjadi jendela 5 detik dengan langkah 2,5 detik. Jendela dipakai untuk analisis segmentasi dan augmentasi eksperimen, bukan untuk menggantikan evaluasi utama.
3. **`split_partisipan(X, y, partisipan, ...)`** membagi data berdasarkan ID partisipan: P01–P05 latih, P06 validasi, P07–P08 uji. Fungsi ini mengikuti split beku dan tidak dipakai untuk membuat split baru di dalam model.

## Keputusan
- Evaluasi utama tetap memakai **satu sekuens utuh 190 frame** per kondisi, bukan rata-rata jendela. Alasannya, target adalah jumlah repetisi per kondisi 20 detik; memecah menjadi jendela akan mengubah definisi target dan menyulitkan perbandingan dengan baseline.
- Jendela geser dipakai untuk **analisis kualitas sinyal** dan dapat dipakai pada Sprint 2 untuk augmentasi berbasis segmen, dengan label repetisi per jendela dihitung secara proporsional.
- Pemotongan 10 frame pertama diverifikasi konsisten dengan `data.muat()`: bentuk berubah dari `(64, 200, 36)` menjadi `(64, 190, 36)`.

## Pengujian
```bash
python -m unittest discover -s tests -p "test_pemotong_jendela.py" -v
```
Pengujian mencakup bentuk hasil trimming, jumlah dan isi jendela geser, split partisipan, serta penanganan input yang terlalu pendek.
