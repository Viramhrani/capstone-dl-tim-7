"""Pemuat data kasus Tim 7 — Data Primer Asli Sesi Meja 5 Volt 16 November 2026.

Kasus Tim 7: Penghitung repetisi peregangan meja kerja (Ruang Cerdas 5 Volt).
Sprint 1 — Tugas: Klasifikasi 4 jenis latihan peregangan dari urutan pose 33 titik
MediaPipe (36 fitur biomekanik sendi tubuh atas, 10 fps).
Hitung repetisi ditunda ke Sprint 2 karena label hitung ulang manual (data/repetisi.csv)
sedang disiapkan dan angka instruksi 10 tidak boleh dipakai langsung sebagai ground truth.

Aturan protokol yang dikunci bersama:
1. Sumber data primer asli: sesi-20261116-155014 (label.csv) + web-20261116-155020-4dc5
   yang diekstrak menjadi data/pose_sesi_16nov.npz.
2. Koreksi geser sistematis ~+28 detik: mengambil jendela bersih 28,0-46,0 detik
   (180 frame = 18,0 detik @ 10 fps; membuang transisi awal 0,5s dan ujung 1,5s dari
   rentang ekstraksi 27,5-47,5s).
3. Pembuangan kondisi ekor blok (posisi 8/8 tiap blok: #8, #16, #24, #32, #40, #48, #56, #64)
   karena jatuh ke jeda ganti partisipan / terpotong (#64); 56 kondisi tersisa memiliki
   deteksi pose 100,0%.
4. Segmentasi jendela geser 4,0 detik (40 frame) dengan langkah 2,0 detik (20 frame) ->
   8 klip/kondisi (448 klip total: 224 latih, 112 validasi, 112 uji).
5. Split beku per partisipan (bebas kebocoran data):
   Latih P01-P04 (4 orang), Validasi P05-P06 (2 orang), Uji holdout P07-P08 (2 orang).
6. Normalisasi z-score fitur dihitung HANYA dari data latih (X_train).
"""
from __future__ import annotations

import csv
from typing import Any

import numpy as np

from src.common import manifest
from src.protokol.pemotong_jendela import (
    buat_jendela_geser,
    pilih_kondisi_dalam_blok,
    split_partisipan,
)

TUGAS = "klasifikasi"

NAMA_KELAS = (
    "angkat kedua lengan",
    "peregangan pergelangan",
    "putar bahu",
    "putar leher pelan",
)

PARTISIPAN_LATIH = ("P01", "P02", "P03", "P04")
PARTISIPAN_VAL = ("P05", "P06")
PARTISIPAN_UJI = ("P07", "P08")

POSISI_MAKS_BLOK = 6        # simpan pos 0..6 (56 kondisi, 100% deteksi pose); buang pos 7 (ekor blok)
IDX_AWAL_JENDELA = 5        # 27,5s + 0,5s = 28,0s setelah t_mulai_host
IDX_AKHIR_JENDELA = 185     # 27,5s + 18,5s = 46,0s setelah t_mulai_host (180 frame = 18,0 detik)
PANJANG_KLIP = 40           # 4,0 detik @ 10 fps
LANGKAH_KLIP = 20           # 2,0 detik @ 10 fps -> 8 klip per kondisi


def _verifikasi_label_csv(no_arr: np.ndarray, part_arr: np.ndarray, lat_arr: np.ndarray) -> None:
    """Pastikan metadata NPZ cocok 100% dengan label_sesi_16nov.csv asli komputer meja."""
    jalur_label = manifest.AKAR / "data" / "label_sesi_16nov.csv"
    if not jalur_label.exists():
        raise FileNotFoundError(
            f"Berkas {jalur_label} tidak ditemukan. Salin label.csv dari sesi-20261116-155014."
        )
    with jalur_label.open("r", encoding="utf-8", newline="") as f:
        tabel = {int(r["no"]): r for r in csv.DictReader(f)}

    for no, p, lat in zip(no_arr.tolist(), part_arr.tolist(), lat_arr.tolist()):
        if no not in tabel:
            raise ValueError(f"Nomor kondisi {no} tidak ditemukan di label_sesi_16nov.csv")
        if tabel[no]["partisipan"] != str(p) or tabel[no]["latihan"] != str(lat):
            raise ValueError(
                f"Ketidakcocokan metadata pada kondisi #{no}: "
                f"NPZ=({p}, {lat}) vs label.csv=({tabel[no]['partisipan']}, {tabel[no]['latihan']})"
            )


def muat_dengan_meta() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]
]:
    """Memuat dataset klasifikasi 4 latihan Tim 7 beserta metadata split & kondisi."""
    manifest.baca()
    jalur_pose = manifest.AKAR / "data" / "pose_sesi_16nov.npz"
    if not jalur_pose.exists():
        raise FileNotFoundError(
            f"Berkas {jalur_pose} tidak ditemukan. Jalankan src/protokol/ekstrak_pose.py "
            "atau salin pose_sesi_16nov.npz milik tim ke folder data/."
        )

    with np.load(jalur_pose, allow_pickle=True) as d:
        X_all = d["X_fitur_36"].astype(np.float32)    # [63, 200, 36]
        no_all = d["no"].astype(np.int64)             # [63]
        part_all = d["partisipan"].astype(str)        # [63]
        lat_all = d["latihan"].astype(str)            # [63]
        yk_all = d["y_kelas"].astype(np.int64)        # [63]
        det_all = d["deteksi_persen"].astype(np.float32)
        nama_fitur = d["nama_fitur_36"].astype(str)

    _verifikasi_label_csv(no_all, part_all, lat_all)

    # 1. Buang kondisi ekor blok (pos 7 dalam blok 0..7) yang jatuh ke jeda ganti partisipan
    mask_bersih = pilih_kondisi_dalam_blok(no_all, posisi_maks_dalam_blok=POSISI_MAKS_BLOK)
    X_kond = X_all[mask_bersih, IDX_AWAL_JENDELA:IDX_AKHIR_JENDELA, :]  # [56, 180, 36]
    y_kond = yk_all[mask_bersih]
    part_kond = part_all[mask_bersih]
    no_kond = no_all[mask_bersih]

    # 2. Segmentasi menjadi klip 4 detik (40 frame) langkah 2 detik (20 frame) -> 8 klip/kondisi
    X_klip, idx_asal = buat_jendela_geser(
        X_kond, panjang_jendela=PANJANG_KLIP, langkah=LANGKAH_KLIP
    )
    y_klip = y_kond[idx_asal]
    part_klip = part_kond[idx_asal]
    no_klip = no_kond[idx_asal]

    # 3. Split beku per partisipan (bebas kebocoran data antar-klip satu partisipan)
    X_train, y_train, X_val, y_val, X_test, y_test = split_partisipan(
        X_klip,
        y_klip,
        part_klip,
        latih_ids=PARTISIPAN_LATIH,
        val_ids=PARTISIPAN_VAL,
        uji_ids=PARTISIPAN_UJI,
    )

    # 4. Normalisasi z-score per fitur HANYA dari data latih
    mu = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True) + 1e-6
    X_train = ((X_train - mu) / std).astype(np.float32)
    X_val = ((X_val - mu) / std).astype(np.float32)
    X_test = ((X_test - mu) / std).astype(np.float32)

    mask_tr = np.isin(part_klip, list(PARTISIPAN_LATIH))
    mask_va = np.isin(part_klip, list(PARTISIPAN_VAL))
    mask_te = np.isin(part_klip, list(PARTISIPAN_UJI))

    meta = {
        "nama_kelas": NAMA_KELAS,
        "nama_fitur": tuple(nama_fitur.tolist()),
        "n_kondisi_total": int(len(no_all)),
        "n_kondisi_pakai": int(mask_bersih.sum()),
        "deteksi_min_pakai": float(det_all[mask_bersih].min()),
        "partisipan_train": part_klip[mask_tr],
        "partisipan_val": part_klip[mask_va],
        "partisipan_test": part_klip[mask_te],
        "no_kondisi_train": no_klip[mask_tr],
        "no_kondisi_val": no_klip[mask_va],
        "no_kondisi_test": no_klip[mask_te],
    }
    return X_train, y_train, X_val, y_val, X_test, y_test, meta


def muat() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Antarmuka baku starter untuk evaluate.py, baseline.py, dan seluruh models/<nim>/run.py."""
    X_train, y_train, X_val, y_val, X_test, y_test, _ = muat_dengan_meta()
    return X_train, y_train, X_val, y_val, X_test, y_test
