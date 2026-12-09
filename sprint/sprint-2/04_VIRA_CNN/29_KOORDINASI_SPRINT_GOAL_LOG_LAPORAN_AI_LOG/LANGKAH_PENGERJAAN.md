# Langkah Pengerjaan Teknis — Backlog `#29` (Vira Putri Maharani)

## Langkah 1 — Persiapan Lingkungan & Cabang Git
1. Pastikan berada di root repositori `C:\Users\asus\workbench-workspace\capstone-dl-tim-7`.
2. Pastikan berkas data primer (`data/label_sesi_16nov.csv` dan `data/pose_sesi_16nov.npz`) ada di folder `data/` tanpa mengubah isinya.
3. Login ke Workbench ITERA menggunakan akun pribadi (`122450129`), buka kartu **`#29`**, dan pindahkan status dari **`Backlog` → `Dikerjakan`** *(wajib untuk nilai alur `B3 proses`)*, lalu kirim **Komentar Awal** dari `KOMENTAR_WORKBENCH.md`.

## Langkah 2 — Menjalankan Kode & Verifikasi Lokal
Jalankan perintah berikut dari root repositori:
```bash
# Verifikasi konsistensi angka & batas kata laporan individu (<= 1.200 kata):
python -c "from pathlib import Path; [print(p.name, len(p.read_text('utf-8').split()), 'kata') for p in sorted(Path('reports/individu').glob('12*.md'))]"
```

## Langkah 3 — Memeriksa Output yang Diharapkan
Cocokkan hasil terminal dan berkas luaran terhadap hasil terverifikasi berikut:
- **Sprint Goal Sprint 2:** Disiapkan & diisi di Papan Tim Workbench sesuai status **L2**.
- **`reports/tim.md`:** Lengkap 6 bagian resmi pembimbing dengan angka 3-seed `mean ± std`, tabel ablation tiap jalur (termasuk `A0/A1` & `P0/P1`), LOPO-CV, tabel 14 kondisi hitung repetisi, alasan Purwarupa B-min, dan batas berlaku data — memisahkan fakta dan interpretasi/dugaan.
- **`AI_LOG.md`:** Memuat baris Sprint 2 jujur dari seluruh **4/4 anggota (`122450129`, `123450063`, `123450070`, `123450073`)** dengan kolom `Apa yang diubah & diverifikasi dari keluarannya` terisi lengkap.
- **`LOG_SPRINT_2.md`:** Catatan lokal lengkap + teks siap tempel `≤ 600` karakter untuk seluruh 4 anggota; Log Vira disinkronkan di Workbench, sementara Arya/Salsabila/Monica perlu mengirim lewat login masing-masing sebelum `10 Des 23.59 WIB`.

Pengecekan wajib:
- Periksa 6 bagian `reports/tim.md`, cek 4 NIM hadir di `AI_LOG.md`, cek Sprint Goal muncul di banner Sprint 2 Workbench, dan pantau tab `Log Sprint` sampai indikator `4/4` hijau.
- Jalankan `python -m pytest -q` dan pastikan seluruh **22/22** pengujian lulus.

## Langkah 4 — Commit, Push, Pull Request, & Review Rekan
1. Periksa berkas yang akan di-commit memakai `git status` (pastikan tidak ada `.jpg`, `.npz`, `.pt`, atau `__pycache__`).
2. Jalankan perintah Git pada `FILE_YANG_HARUS_DI_GITHUB.md` untuk push ke cabang `122450129/sprint-2`.
3. Buka **Pull Request** ke `main` di `https://github.com/Viramhrani/capstone-dl-tim-7/pulls` dan minta minimal 1 rekan melakukan review (serta lakukan review untuk 1 PR rekan!).

## Langkah 5 — Pembaruan Workbench & Log Sprint 2
1. Tempel URL Pull Request pada kolom **Tautan** di kartu `#29` Workbench.
2. Kirim **Komentar Akhir / Pengajuan Review** dari `KOMENTAR_WORKBENCH.md` (ganti placeholder URL PR dengan tautan PR asli).
3. Pindahkan kartu `#29` dari **`Dikerjakan` → `Review`**.
4. Kirim **Log Sprint 2** di tab `Log Sprint` Workbench sebelum **`10 Desember 2026, 23.59 WIB`** (salin teks khusus `Vira Putri Maharani` dari `sprint/sprint-2/LOG_SPRINT_2.md` yang sudah menyebut nomor kartu `#29`).
