# Pembagian Tugas & Ketergantungan Backlog Sprint 2 — Tim 7

Pembagian di bawah ini dicocokkan langsung dengan **Kontrak Tim Workbench** dan **10 kartu resmi Sprint 2 (`#20`–`#29`)**. Dua kartu berlabel `integrator` (`#26`, `#28`) yang semula belum memiliki penanggung jawab di Workbench dipetakan kepada **Salsabila Putri Maharani (`123450070`)** sesuai peran resminya sebagai *Analis Utama & Integrator* (kolaborasi dengan Koordinator **Vira**).

---

## 1. Pemetaan Per Anggota

| Anggota | NIM | Jalur Model | Tugas Sampingan | Backlog Sprint 2 | Total Poin | Folder Paket Sprint 2 |
|---|---|---|---|---|---:|---|
| **Arya Muda Siregar** | `123450063` | **RNN** (`BiGRUKlasifikasi`) | Reproduksi & Purwarupa | **`#21`**, **`#27`** | **10** | `sprint/sprint-2/01_ARYA_RNN/` |
| **Salsabila Putri Maharani** | `123450070` | **Transformer** (`PatchTransformerKlasifikasi`) | Analis Utama & Integrator | **`#22`**, **`#24`**, **`#26`** *(integrator)*, **`#28`** *(integrator)* | **16** | `sprint/sprint-2/02_SALSABILA_TRANSFORMER/` |
| **Monica Patricia Tanjung** | `123450073` | **Autoencoder** (`TemporalAEKlasifikasi`) | Penjaga Data & Evaluasi | **`#25`** *(tenggat 6 Des!)*, **`#23`** | **8** | `sprint/sprint-2/03_MONICA_AE/` |
| **Vira Putri Maharani** | `122450129` | **CNN** (`TemporalCNN`) | Koordinator Tim | **`#20`**, **`#29`** | **7** | `sprint/sprint-2/04_VIRA_CNN/` |

---

## 2. Alur Ketergantungan (Urutan Eksekusi)

```text
[1] #25 Monica (6 Des) — Protokol L2, sakelar A0/A1, mutu.py, pytest, data/acuan_hitungan.csv
        │
        ├──► [2] #20 Vira (7 Des)      — CNN GroupNorm + clamp, ablation ≥2, 3 seed, PR ke main
        ├──► [2] #21 Arya (7 Des)      — RNN Bi-GRU clamp, ablation ≥2, 3 seed, PR ke main
        ├──► [2] #22 Salsabila (7 Des) — Transformer Patchify, ablation ≥2, 3 seed, PR ke main
        ├──► [2] #23 Monica (7 Des)    — AE GroupNorm + clamp, ablation ≥2, 3 seed, PR ke main
        └──► [2] #24 Salsabila (7 Des) — Pembanding non-DL RF/SVM, ablation fitur/bobot, 3 seed, PR ke main
                    │
                    ▼
[3] #26 Salsabila + Vira (8 Des) — Review & merge semua PR -> python run_all.py --seeds 1 2 3 -> hasil_komparasi.md
                    │
                    ├──► [4] #27 Arya (8 Des)      — Purwarupa B-min (ONNX + hitung_repetisi.py), ukuran KB, latensi ms, 3–5 contoh val
                    ├──► [5] #28 Salsabila (9 Des) — Rapikan repo, README Cara Menjalankan Ulang, uji klon bersih, draf Portofolio
                    └──► [5] #29 Vira (9 Des)      — Sprint Goal, Log Sprint 4/4, reports/tim.md (6 bagian), AI_LOG.md (4/4 anggota)
```

---

## 3. Kewajiban Individual per Anggota (Untuk Nilai `B3 Proses` & Lampu Hijau 4/4)

Agar lampu Sprint 2 mencapai **`4/4 Hijau`** dan skor `B3 proses` maksimal:
1. **Login akun Workbench masing-masing** (menghilangkan status `Senyap` di *Denyut tim*).
2. **Pindahkan setiap kartu milik sendiri** secara bertahap: `Backlog → Dikerjakan → Review` (JANGAN lompat langsung ke `Review` atau `Selesai`!).
3. **Tempel tautan bukti GitHub** (URL Pull Request / file hasil) di kolom *Tautan* & komentar kartu sebelum mengajukan `Review`.
4. **Buka Pull Request dari cabang akun GitHub masing-masing** (`<nim>/kerja` atau `<nim>/sprint-2`) dan **lakukan minimal 1 Review PR untuk rekan** (catat di `Bukti kontribusi` bila perlu).
5. **Isi Log Sprint 2** di Workbench sebelum **`10 Des 2026, 23.59 WIB`** (ketiga kotak `Selesai`, `Berikutnya`, `Hambatan` wajib terisi dan menyebut nomor kartu masing-masing).
6. **Periksa `AI_LOG.md`** dan pastikan baris atas NIM masing-masing terisi jujur pada kolom *"Apa yang diubah & diverifikasi dari keluarannya"*.
7. **Verifikasi manual 2 penghitung (`Arya` & `Monica`)** pada `data/acuan_hitungan.csv` menggunakan lembar kurva pose tanpa wajah sebelum klaim final MAE repetisi manusia.
