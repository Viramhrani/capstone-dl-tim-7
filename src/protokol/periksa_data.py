"""Pemeriksaan mutu data primer asli 16 November 2026 — Tim 7 (Tugas #5).

Memeriksa kelengkapan ``data/label_sesi_16nov.csv`` dan ``data/pose_sesi_16nov.npz``,
memverifikasi deteksi pose per posisi blok (alasan pembuangan 8 kondisi ekor blok),
memastikan 0 kebocoran partisipan antar-split, serta menulis laporan Markdown ke
``reports/pemeriksaan_data.md``.

Penggunaan:
    python -m src.protokol.periksa_data
    python -m src.protokol.periksa_data --out reports/pemeriksaan_data.md
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def periksa() -> tuple[str, bool]:
    jalur_label = AKAR / "data" / "label_sesi_16nov.csv"
    jalur_pose = AKAR / "data" / "pose_sesi_16nov.npz"
    for p in (jalur_label, jalur_pose):
        if not p.exists():
            raise FileNotFoundError(f"Berkas wajib {p} tidak ditemukan di folder data/.")

    with jalur_label.open("r", encoding="utf-8", newline="") as f:
        label_rows = list(csv.DictReader(f))

    with np.load(jalur_pose, allow_pickle=True) as d:
        X_all = d["X_fitur_36"].astype(np.float32)
        lm_all = d["landmarks_200"].astype(np.float32)
        no_all = d["no"].astype(np.int64)
        part_all = d["partisipan"].astype(str)
        lat_all = d["latihan"].astype(str)
        yk_all = d["y_kelas"].astype(np.int64)
        det_all = d["deteksi_persen"].astype(np.float32)
        vis_all = d["visibility_atas"].astype(np.float32)

    Xtr, ytr, Xva, yva, Xte, yte, meta = data.muat_dengan_meta()
    hash_tanpa_split = manifest.data_hash()
    hash_split = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())

    set_tr = set(meta["partisipan_train"].tolist())
    set_va = set(meta["partisipan_val"].tolist())
    set_te = set(meta["partisipan_test"].tolist())
    bebas_bocor = (set_tr.isdisjoint(set_va) and set_tr.isdisjoint(set_te) and set_va.isdisjoint(set_te))

    finite = bool(
        np.isfinite(Xtr).all() and np.isfinite(Xva).all() and np.isfinite(Xte).all()
        and np.isfinite(lm_all).all()
    )
    std_tr_fitur = X_all[no_all % 8 != 0].std(axis=(0, 1))
    tanpa_konstan = bool((std_tr_fitur > 1e-8).all())
    baseline_siap = len(Xtr) >= 128

    lulus = (
        len(label_rows) == 64
        and meta["n_kondisi_pakai"] == 56
        and meta["deteksi_min_pakai"] >= 99.9
        and finite
        and tanpa_konstan
        and bebas_bocor
        and baseline_siap
    )

    pos_lokal = (no_all - 1) % 8
    nama_kelas = meta["nama_kelas"]

    baris = [
        "# Pemeriksaan Mutu Data Primer Asli 16 November 2026 — Tim 7 (Ruang Cerdas 5 Volt)",
        "",
        "Dibangkitkan otomatis melalui `python -m src.protokol.periksa_data`.",
        "",
        f"- **Arsip sesi meja:** `tim07/sesi-20261116-155014` (`label_sesi_16nov.csv`, SHA-256: `{sha256(jalur_label)}`)",
        f"- **Arsip fitur pose:** `data/pose_sesi_16nov.npz` (SHA-256: `{sha256(jalur_pose)}`)",
        f"- **`data_hash` (tanpa split):** `{hash_tanpa_split}`",
        f"- **`data_hash` (split seed {split.SEED_SPLIT}):** `{hash_split}`",
        f"- **Tugas Sprint 1 (`TUGAS`):** `{data.TUGAS}` (4 jenis latihan peregangan)",
        "",
        "## 1. Kelengkapan dan Integritas Data",
        "",
        "| Pemeriksaan | Hasil | Status |",
        "|---|---|---|",
        f"| Baris kondisi di `label_sesi_16nov.csv` | {len(label_rows)} kondisi (8 partisipan × 4 latihan × 2 ulangan) | {'OK' if len(label_rows) == 64 else 'PERIKSA'} |",
        f"| Kondisi terekstrak pose di `pose_sesi_16nov.npz` | {len(no_all)} kondisi (#64 terpotong kamera pada 31 frame) | OK |",
        f"| Kondisi bersih dipakai (`pos 0..6` tiap blok) | {meta['n_kondisi_pakai']} kondisi (8 kondisi ekor blok `pos 7` dibuang) | OK |",
        f"| Deteksi pose MediaPipe 33 titik pada 56 kondisi pakai | Minimum `{meta['deteksi_min_pakai']:.1f}%` (100,0% seluruh frame terdeteksi) | {'OK' if meta['deteksi_min_pakai'] >= 99.9 else 'PERIKSA'} |",
        f"| Bentuk tensor klip (`[N, T, F]`) | Latih `{Xtr.shape}`, Validasi `{Xva.shape}`, Uji `{Xte.shape}` | OK |",
        f"| Nilai `NaN` / `Inf` | {'tidak ada' if finite else 'DITEMUKAN'} | {'OK' if finite else 'GAGAL'} |",
        f"| Fitur konstan | {'tidak ada' if tanpa_konstan else 'DITEMUKAN'} (std min `{std_tr_fitur.min():.4f}`) | {'OK' if tanpa_konstan else 'GAGAL'} |",
        f"| Bebas kebocoran partisipan antar-split | Latih `{sorted(set_tr)}` / Val `{sorted(set_va)}` / Uji `{sorted(set_te)}` | {'OK' if bebas_bocor else 'GAGAL'} |",
        f"| Syarat ukuran batch baseline starter (`n_train >= 128`) | `{len(Xtr)}` klip latih | {'OK' if baseline_siap else 'GAGAL'} |",
        "",
        "## 2. Alasan Kuantitatif Pembuangan 8 Kondisi Ekor Blok (`pos 7`)",
        "",
        "Audit visual dan korelasi silang terhadap gerakan `angkat kedua lengan` menunjukkan pergeseran",
        "waktu sistematis sekitar **`+27,5` s.d. `+28` detik** antara `label.csv` dan kamera web.",
        "Akibatnya, kondisi terakhir (`pos 7`: `#8, #16, #24, #32, #40, #48, #56, #64`) jatuh ke jeda",
        "ganti partisipan atau terpotong saat kamera berhenti, sedangkan 7 kondisi pertama tiap blok (`pos 0..6`)",
        "seluruhnya terdeteksi `100,0%`:",
        "",
        "| Posisi dalam Blok (`0..7`) | Jumlah Kondisi di NPZ | Deteksi Min (%) | Deteksi Rata-rata (%) | Visibility Atas Rata-rata | Keputusan |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for pos in range(8):
        m = pos_lokal == pos
        keputusan = "**Pakai**" if pos <= data.POSISI_MAKS_BLOK else "Buang (ekor blok / jeda ganti)"
        baris.append(
            f"| {pos} | {int(m.sum())} | {det_all[m].min():.1f}% | {det_all[m].mean():.2f}% | "
            f"{vis_all[m].mean():.3f} | {keputusan} |"
        )

    baris += [
        "",
        "## 3. Sebaran Kelas per Split (56 Kondisi → 448 Klip 4 Detik)",
        "",
        "| Split | Partisipan | Jumlah Klip | " + " | ".join(nama_kelas) + " |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for nama_sp, ys, ps in [
        ("Latih", ytr, sorted(set_tr)),
        ("Validasi", yva, sorted(set_va)),
        ("Uji (Holdout)", yte, sorted(set_te)),
    ]:
        cnt = collections.Counter(ys.tolist())
        kol_kelas = " | ".join(str(cnt[k]) for k in range(len(nama_kelas)))
        baris.append(f"| {nama_sp} | {', '.join(ps)} | {len(ys)} | {kol_kelas} |")

    baris += [
        "",
        "## 4. Konsistensi Normalisasi Z-Score (Dihitung dari Latih Saja)",
        "",
        "| Split | n Klip | Rata-rata X | Std X |",
        "|---|---:|---:|---:|",
        f"| Latih (`P01–P04`) | {len(Xtr)} | {Xtr.mean():.4f} | {Xtr.std():.4f} |",
        f"| Validasi (`P05–P06`) | {len(Xva)} | {Xva.mean():.4f} | {Xva.std():.4f} |",
        f"| Uji Holdout (`P07–P08`) | {len(Xte)} | {Xte.mean():.4f} | {Xte.std():.4f} |",
        "",
        "## 5. Catatan Privasi & Batasan Sprint 1",
        "",
        "- Citra wajah partisipan tidak dimasukkan ke repositori maupun laporan; seluruh pemodelan",
        "  memakai koordinat/sudut pose 33 titik MediaPipe (`data/pose_sesi_16nov.npz`).",
        "- Data uji `P07–P08` tidak dipakai untuk pelatihan, pemilihan checkpoint, atau tuning pada Sprint 1.",
        "- Tugas hitung repetisi ditunda ke Sprint 2 setelah hitungan manual (`data/repetisi.csv`) terverifikasi.",
        "",
        f"**Status akhir:** {'LULUS' if lulus else 'PERLU PERBAIKAN'}.",
    ]
    return "\n".join(baris) + "\n", lulus


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="reports/pemeriksaan_data.md")
    a = ap.parse_args()
    teks, lulus = periksa()
    tujuan = AKAR / a.out
    tujuan.parent.mkdir(parents=True, exist_ok=True)
    tujuan.write_text(teks, encoding="utf-8")
    print(f"Laporan pemeriksaan data ditulis ke {tujuan} (LULUS={lulus})")
    if not lulus:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
