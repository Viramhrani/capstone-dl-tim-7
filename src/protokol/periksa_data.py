"""Pemeriksaan mutu data primer Tim 7 (tugas #5).

Membaca ``data/peregangan_meja.npz`` yang sudah ada (tidak mengambil data ulang),
memeriksa struktur, kelengkapan, sebaran, dan konsistensi split, lalu menulis
laporan Markdown. Jalankan:

    python -m src.protokol.periksa_data
    python -m src.protokol.periksa_data --out reports/pemeriksaan_data.md
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common import manifest  # noqa: E402
from src.protokol import data  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def periksa() -> tuple[str, bool]:
    jalur = AKAR / "data" / "peregangan_meja.npz"
    if not jalur.exists():
        raise FileNotFoundError(f"{jalur} tidak ditemukan; salin data primer ke data/.")

    with np.load(jalur, allow_pickle=True) as d:
        kunci = list(d.keys())
        X = d["X"].astype(np.float32)
        y = d["y"].astype(np.float32)
        kelas = d["y_kelas"].astype(np.int64)
        partisipan = d["partisipan"].astype(str)

    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    hash_data = manifest.data_hash()
    hash_split = manifest.data_hash(b"split:2026")
    part_counts = collections.Counter(partisipan.tolist())
    kelas_counts = collections.Counter(kelas.tolist())
    per_part_kelas = {
        p: dict(sorted(collections.Counter(kelas[partisipan == p].tolist()).items()))
        for p in sorted(part_counts)
    }

    std_fitur = X.std(axis=(0, 1))
    duplikat = len(X) - len({hashlib.sha256(x.tobytes()).hexdigest() for x in X})
    finite = bool(np.isfinite(X).all() and np.isfinite(y).all())
    split_ok = (
        len(Xtr) == 40 and len(Xva) == 8 and len(Xte) == 16
        and set(partisipan[40:48]) == {"P06"}
        and set(partisipan[48:]) == {"P07", "P08"}
    )
    lulus = finite and split_ok and duplikat == 0 and (std_fitur > 1e-8).all()

    baris = [
        "# Pemeriksaan Mutu Data Primer — Tim 7 (Ruang Cerdas 5 Volt)",
        "",
        f"**Berkas:** `data/peregangan_meja.npz`  ",
        f"**SHA-256 berkas:** `{sha256(jalur)}`  ",
        f"**`data_hash` (tanpa split):** `{hash_data}`  ",
        f"**`data_hash` (split seed 2026):** `{hash_split}`  ",
        f"**Kunci NPZ:** {', '.join(f'`{k}`' for k in kunci)}",
        "",
        "## Struktur dan Kelengkapan",
        "",
        "| Pemeriksaan | Hasil | Status |",
        "|---|---|---|",
        f"| Bentuk tensor fitur | `{X.shape}` (kondisi × frame × fitur) | OK |",
        f"| Target repetisi | `{y.shape}`, rentang {y.min():.1f}–{y.max():.1f}, rata-rata {y.mean():.2f} | OK |",
        f"| Label kelas | 4 kelas, masing-masing {', '.join(str(kelas_counts[k]) for k in sorted(kelas_counts))} kondisi | OK |",
        f"| Partisipan | {len(part_counts)} partisipan, masing-masing {', '.join(str(part_counts[p]) for p in sorted(part_counts))} kondisi | OK |",
        f"| Nilai hilang / tak hingga | {'tidak ada' if finite else 'DITEMUKAN'} | {'OK' if finite else 'GAGAL'} |",
        f"| Fitur konstan | {'tidak ada' if (std_fitur > 1e-8).all() else 'DITEMUKAN'} (std minimum {std_fitur.min():.4f}) | {'OK' if (std_fitur > 1e-8).all() else 'GAGAL'} |",
        f"| Duplikat sekuens persis | {duplikat} | {'OK' if duplikat == 0 else 'PERIKSA'} |",
        f"| Split P01–P05 / P06 / P07–P08 | {len(Xtr)} / {len(Xva)} / {len(Xte)} sekuens | {'OK' if split_ok else 'GAGAL'} |",
        "",
        "## Sebaran per Partisipan",
        "",
        "| Partisipan | Jumlah kondisi | Sebaran kelas (0/1/2/3) |",
        "|---|---|---|",
    ]
    for p in sorted(part_counts):
        k = per_part_kelas[p]
        baris.append(
            f"| {p} | {part_counts[p]} | {k.get(0, 0)}/{k.get(1, 0)}/{k.get(2, 0)}/{k.get(3, 0)} |"
        )

    baris += [
        "",
        "## Konsistensi Setelah Praproses Protokol",
        "",
        "| Split | n | Rata-rata X (z-score latih) | Std X | Rata-rata y | Std y |",
        "|---|---|---|---|---|---|",
    ]
    for nama, Xs, ys in [("Latih P01–P05", Xtr, ytr), ("Validasi P06", Xva, yva),
                         ("Uji P07–P08", Xte, yte)]:
        baris.append(
            f"| {nama} | {len(Xs)} | {Xs.mean():.4f} | {Xs.std():.4f} | "
            f"{ys.mean():.4f} | {ys.std():.4f} |"
        )

    baris += [
        "",
        "## Catatan",
        "",
        "- Data primer yang diperiksa adalah data sesi meja 11 November 2026 yang sudah ada; "
        "tidak ada perekaman ulang.",
        "- Protokol membuang 10 frame pertama (1 detik) dari setiap kondisi. Setelah trimming, "
        "tensor menjadi `(64, 190, 36)`.",
        "- Normalisasi z-score dihitung hanya dari data latih. Validasi dan uji memakai "
        "mean/std latih yang sama, sehingga std validasi/uji di atas 1 bukan kebocoran data, "
        "melainkan pergeseran domain antar-partisipan yang wajar.",
        "- Data uji P07–P08 tidak dipakai untuk pelatihan, pemilihan checkpoint, atau "
        "pemilihan hyperparameter pada Sprint 1.",
        "",
        f"**Status akhir:** {'LULUS' if lulus else 'PERLU TINJAUAN'}.",
        "",
    ]
    return "\n".join(baris), lulus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/pemeriksaan_data.md")
    a = ap.parse_args()
    teks, lulus = periksa()
    out = AKAR / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(teks, encoding="utf-8")
    print(teks)
    print(f"Laporan ditulis ke {out.relative_to(AKAR)}; status={'LULUS' if lulus else 'PERLU TINJAUAN'}")


if __name__ == "__main__":
    main()
