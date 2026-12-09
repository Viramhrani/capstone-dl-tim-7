# Langkah Pengerjaan Teknis — Backlog `#28` (Salsabila Putri Maharani (Kolab: Vira))

## Langkah 1 — Persiapan Lingkungan & Cabang Git
1. Pastikan berada di root repositori `C:\Users\asus\workbench-workspace\capstone-dl-tim-7`.
2. Pastikan berkas data primer (`data/label_sesi_16nov.csv` dan `data/pose_sesi_16nov.npz`) ada di folder `data/` tanpa mengubah isinya.
3. Login ke Workbench ITERA menggunakan akun pribadi (`123450070`), buka kartu **`#28`**, dan pindahkan status dari **`Backlog` → `Dikerjakan`** *(wajib untuk nilai alur `B3 proses`)*, lalu kirim **Komentar Awal** dari `KOMENTAR_WORKBENCH.md`.

## Langkah 2 — Menjalankan Kode & Verifikasi Lokal
Jalankan perintah berikut dari root repositori:
```bash
# Uji klon bersih di folder terpisah (bukan folder kerja utama):
git clone <url-atau-repo-lokal> C:\Temp\uji-klon-tim7
cd C:\Temp\uji-klon-tim7
# Salin 2 berkas MANIFEST (data/label_sesi_16nov.csv & data/pose_sesi_16nov.npz)
python -m src.protokol.mutu
python -m pytest -q
python run_all.py --seeds 1 2 3
python -m src.tim.hitung_repetisi --acuan data/acuan_hitungan.csv
python purwarupa/inferensi.py --kondisi 3 6 43 45 47
```

## Langkah 3 — Memeriksa Output yang Diharapkan
Cocokkan hasil terminal dan berkas luaran terhadap hasil terverifikasi berikut:
- `README.md` telah diperbarui memenuhi seluruh elemen *Ikhtisar* Portofolio (kasus, protokol L2, tabel 3-seed & LOPO-CV, Purwarupa B-min `184,19 KB` / `0,606 ms`, 5 contoh validasi, batas data, anggota, tautan `reports/tim.md` & `AI_LOG.md`, serta `Cara menjalankan ulang`).
- `.gitignore` dan `requirements.txt` terkunci (`==`) sudah bersih; gambar sampul bebas wajah siap di `reports/grafik_sprint2_ringkasan.png`.
- Uji klon bersih dilakukan pada folder terpisah dan log lengkapnya dicatat di `hasil_pekerjaan/log_klon_bersih.txt`.
- **Tindakan manual pengguna yang tersisa:** Impor repo dari GitHub ke `https://sd.itera.ac.id/portofolio/` (memerlukan login & otorisasi OAuth GitHub setelah seluruh PR di-merge ke `main`), unggah `reports/grafik_sprint2_ringkasan.png` sebagai sampul (bebas wajah), biarkan berstatus **draf**, lalu tempel tautannya di komentar kartu `#28`.

Pengecekan wajib:
- Periksa `hasil_pekerjaan/log_klon_bersih.txt` (semua perintah exit code 0, `data_hash` identik `6ba5043ae5c45b7be5631417843f7733`) dan pastikan tampilan `README.md` di GitHub & draf Portofolio rapi tanpa tautan rusak atau wajah partisipan.
- Jalankan `python -m pytest -q` dan pastikan seluruh **22/22** pengujian lulus.

## Langkah 4 — Commit, Push, Pull Request, & Review Rekan
1. Periksa berkas yang akan di-commit memakai `git status` (pastikan tidak ada `.jpg`, `.npz`, `.pt`, atau `__pycache__`).
2. Jalankan perintah Git pada `FILE_YANG_HARUS_DI_GITHUB.md` untuk push ke cabang `123450070/sprint-2 (lalu main)`.
3. Buka **Pull Request** ke `main` di `https://github.com/Viramhrani/capstone-dl-tim-7/pulls` dan minta minimal 1 rekan melakukan review (serta lakukan review untuk 1 PR rekan!).

## Langkah 5 — Pembaruan Workbench & Log Sprint 2
1. Tempel URL Pull Request pada kolom **Tautan** di kartu `#28` Workbench.
2. Kirim **Komentar Akhir / Pengajuan Review** dari `KOMENTAR_WORKBENCH.md` (ganti placeholder URL PR dengan tautan PR asli).
3. Pindahkan kartu `#28` dari **`Dikerjakan` → `Review`**.
4. Kirim **Log Sprint 2** di tab `Log Sprint` Workbench sebelum **`10 Desember 2026, 23.59 WIB`** (salin teks khusus `Salsabila Putri Maharani (Kolab: Vira)` dari `sprint/sprint-2/LOG_SPRINT_2.md` yang sudah menyebut nomor kartu `#28`).
