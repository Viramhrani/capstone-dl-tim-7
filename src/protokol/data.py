"""Pemuat data kasus Tim 7 — Data Primer Asli Sesi Meja 5 Volt 16 November 2026 (Sprint 1 & Sprint 2).

Kasus Tim 7: Penghitung repetisi peregangan meja kerja (Ruang Cerdas 5 Volt).
Status protokol: L2 — data menjawab pertanyaan setelah koreksi geser label (+28 detik)
dan pembuangan 8 kondisi ekor blok.

Aturan protokol yang dikunci bersama:
1. Sumber data primer asli: sesi-20261116-155014 (label.csv) + web-20261116-155020-4dc5
   yang diekstrak menjadi data/pose_sesi_16nov.npz (33 titik pose MediaPipe -> 36 fitur
   biomekanik sendi tubuh atas, 10 fps, tanpa menyimpan wajah partisipan).
2. Koreksi geser sistematis ~+28 detik (mode A1, baku): mengambil jendela bersih
   28,0-46,0 detik (180 frame = 18,0 detik @ 10 fps) dan membuang 8 kondisi ekor blok
   (pos 7 tiap blok: #8, #16, #24, #32, #40, #48, #56, #64); 56 kondisi tersisa memiliki
   deteksi pose 100,0%.
3. Sakelar Sprint 2 untuk ablation wajib sebelum vs sesudah koreksi (A0 vs A1):
   - koreksi=True (bawaan): protokol A1 (jendela 28,0-46,0s + buang ekor blok).
   - koreksi=False atau env PROTOKOL_TANPA_KOREKSI=1: protokol A0 (tanpa koreksi geser
     + tanpa filter ekor blok) untuk membuktikan perlunya koreksi L2 secara kuantitatif.
4. Segmentasi jendela geser 4,0 detik (40 frame) langkah 2,0 detik (20 frame) ->
   8 klip/kondisi (448 klip total: 224 latih, 112 validasi, 112 uji).
5. Split beku per partisipan (bebas kebocoran data):
   Latih P01-P04 (4 orang), Validasi P05-P06 (2 orang), Uji holdout P07-P08 (2 orang,
   TERSEGEL selama Sprint 1 & Sprint 2 — jangan pernah jalankan --final di Sprint 2).
6. Normalisasi z-score fitur dihitung HANYA dari data latih (X_train).
"""
from __future__ import annotations

import csv
import os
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
PARTISIPAN_NON_UJI = PARTISIPAN_LATIH + PARTISIPAN_VAL  # 6 partisipan untuk LOPO-CV

POSISI_MAKS_BLOK = 6        # simpan pos 0..6 (56 kondisi, 100% deteksi pose); buang pos 7 (ekor blok)
IDX_AWAL_JENDELA = 5        # 27,5s + 0,5s = 28,0s setelah t_mulai_host
IDX_AKHIR_JENDELA = 185     # 27,5s + 18,5s = 46,0s setelah t_mulai_host (180 frame = 18,0 detik)
PANJANG_KLIP = 40           # 4,0 detik @ 10 fps
LANGKAH_KLIP = 20           # 2,0 detik @ 10 fps -> 8 klip per kondisi

# Pengelompokan 36 fitur biomekanik untuk ablation fitur Sprint 2:
# 0..23: 24 koordinat relatif sendi (hidung, telinga, bahu, siku, pergelangan, telunjuk, kelingking)
# 24..35: 12 sudut sendi & orientasi kepala/bahu (invariant terhadap translasi kamera)
INDEKS_KOORDINAT_24 = tuple(range(0, 24))
INDEKS_SUDUT_12 = tuple(range(24, 36))
INDEKS_TANPA_JANGKAR_BAHU_34 = tuple(i for i in range(36) if i not in (6, 8))  # buang bahu_L_dx, bahu_R_dx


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


def _resolusi_koreksi(koreksi: bool | None) -> bool:
    if koreksi is not None:
        return bool(koreksi)
    env_val = os.environ.get("PROTOKOL_TANPA_KOREKSI", "").strip().lower()
    return env_val not in {"1", "true", "ya", "yes"}


def _muat_kondisi_dasar(koreksi: bool = True) -> dict[str, Any]:
    """Muat tensor tingkat kondisi [N_kond, 180, 36] untuk mode A1 (koreksi=True) atau A0 (koreksi=False)."""
    manifest.baca()
    jalur_pose = manifest.AKAR / "data" / "pose_sesi_16nov.npz"
    if not jalur_pose.exists():
        raise FileNotFoundError(
            f"Berkas {jalur_pose} tidak ditemukan. Jalankan src/protokol/ekstrak_pose.py "
            "atau salin pose_sesi_16nov.npz milik tim ke folder data/."
        )

    if not koreksi:
        jalur_a0 = manifest.AKAR / "data" / "pose_sesi_16nov_tanpa_koreksi.npz"
        if jalur_a0.exists():
            with np.load(jalur_a0, allow_pickle=True) as d0:
                X_all = d0["X_fitur_36"].astype(np.float32)
                no_all = d0["no"].astype(np.int64)
                part_all = d0["partisipan"].astype(str)
                lat_all = d0["latihan"].astype(str)
                yk_all = d0["y_kelas"].astype(np.int64)
                det_all = d0["deteksi_persen"].astype(np.float32)
                nama_fitur = d0["nama_fitur_36"].astype(str)
            _verifikasi_label_csv(no_all, part_all, lat_all)
            # A0: tanpa koreksi geser (+0,0s) dan tanpa buang ekor blok (180 frame awal 1,0-19,0s)
            X_kond = X_all[:, 10:190, :]
            return {
                "X_kond": X_kond,
                "y_kond": yk_all,
                "part_kond": part_all,
                "no_kond": no_all,
                "det_kond": det_all,
                "nama_fitur": tuple(nama_fitur.tolist()),
                "n_kondisi_total": int(len(no_all)),
                "mode_koreksi": "A0_tanpa_koreksi_lag0_ekstrak_kamera",
            }

    with np.load(jalur_pose, allow_pickle=True) as d:
        X_all = d["X_fitur_36"].astype(np.float32)    # [63, 200, 36]
        no_all = d["no"].astype(np.int64)             # [63]
        part_all = d["partisipan"].astype(str)        # [63]
        lat_all = d["latihan"].astype(str)            # [63]
        yk_all = d["y_kelas"].astype(np.int64)        # [63]
        det_all = d["deteksi_persen"].astype(np.float32)
        nama_fitur = d["nama_fitur_36"].astype(str)

    _verifikasi_label_csv(no_all, part_all, lat_all)

    if koreksi:
        mask_bersih = pilih_kondisi_dalam_blok(no_all, posisi_maks_dalam_blok=POSISI_MAKS_BLOK)
        return {
            "X_kond": X_all[mask_bersih, IDX_AWAL_JENDELA:IDX_AKHIR_JENDELA, :],  # [56, 180, 36]
            "y_kond": yk_all[mask_bersih],
            "part_kond": part_all[mask_bersih],
            "no_kond": no_all[mask_bersih],
            "det_kond": det_all[mask_bersih],
            "nama_fitur": tuple(nama_fitur.tolist()),
            "n_kondisi_total": int(len(no_all)),
            "mode_koreksi": "A1_koreksi_28_46s_buang_ekor_blok",
        }

    # Fallback A0 (bila klon bersih tidak memiliki pose_sesi_16nov_tanpa_koreksi.npz):
    # Pada lag=0s, jendela label kondisi k jatuh ~28s lebih awal (~1 kondisi lebih mundur dalam blok)
    # serta tidak membuang kondisi ekor blok (pos 7).
    jalur_label = manifest.AKAR / "data" / "label_sesi_16nov.csv"
    with jalur_label.open("r", encoding="utf-8", newline="") as f:
        label_by_no = {int(r["no"]): r for r in csv.DictReader(f)}

    X_a0, y_a0, p_a0, no_a0, det_a0 = [], [], [], [], []
    kelas_idx = {k: i for i, k in enumerate(NAMA_KELAS)}
    for i, no in enumerate(no_all.tolist()):
        pos = (no - 1) % 8
        # Pose pada slot no (+27,5s) secara fisik terjadi saat label no+1 (sekitar +20,5s)
        # sehingga bila label dipakai tanpa geser, pose no tertukar ke label no+1 (atau ekor blok)
        no_label_salah = no + 1 if pos < 7 else no
        if no_label_salah in label_by_no:
            X_a0.append(X_all[i, 10:190, :])
            y_a0.append(kelas_idx[label_by_no[no_label_salah]["latihan"]])
            p_a0.append(str(part_all[i]))
            no_a0.append(int(no_label_salah))
            det_a0.append(float(det_all[i]))

    return {
        "X_kond": np.stack(X_a0, axis=0).astype(np.float32),
        "y_kond": np.asarray(y_a0, dtype=np.int64),
        "part_kond": np.asarray(p_a0, dtype=str),
        "no_kond": np.asarray(no_a0, dtype=np.int64),
        "det_kond": np.asarray(det_a0, dtype=np.float32),
        "nama_fitur": tuple(nama_fitur.tolist()),
        "n_kondisi_total": int(len(no_all)),
        "mode_koreksi": "A0_tanpa_koreksi_rekonstruksi_geser_blok",
    }


def muat_dengan_meta(koreksi: bool | None = None) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]
]:
    """Memuat dataset klasifikasi 4 latihan Tim 7 beserta metadata split & kondisi.

    Parameter ``koreksi``:
        - ``True`` (bawaan): Protokol A1 (koreksi geser +28s, jendela 28,0-46,0s, buang ekor blok).
        - ``False``: Protokol A0 (sebelum koreksi) untuk ablation wajib Sprint 2.
        - ``None``: mengikuti variabel lingkungan ``PROTOKOL_TANPA_KOREKSI`` (bawaan True).
    """
    pakai_koreksi = _resolusi_koreksi(koreksi)
    dasar = _muat_kondisi_dasar(koreksi=pakai_koreksi)
    X_kond = dasar["X_kond"]
    y_kond = dasar["y_kond"]
    part_kond = dasar["part_kond"]
    no_kond = dasar["no_kond"]
    det_kond = dasar["det_kond"]

    # Segmentasi menjadi klip 4 detik (40 frame) langkah 2 detik (20 frame) -> 8 klip/kondisi
    X_klip, idx_asal = buat_jendela_geser(
        X_kond, panjang_jendela=PANJANG_KLIP, langkah=LANGKAH_KLIP
    )
    y_klip = y_kond[idx_asal]
    part_klip = part_kond[idx_asal]
    no_klip = no_kond[idx_asal]

    # Split beku per partisipan (bebas kebocoran data antar-klip satu partisipan)
    X_train, y_train, X_val, y_val, X_test, y_test = split_partisipan(
        X_klip,
        y_klip,
        part_klip,
        latih_ids=PARTISIPAN_LATIH,
        val_ids=PARTISIPAN_VAL,
        uji_ids=PARTISIPAN_UJI,
    )

    # Normalisasi z-score per fitur HANYA dari data latih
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
        "nama_fitur": dasar["nama_fitur"],
        "mode_koreksi": dasar["mode_koreksi"],
        "koreksi": pakai_koreksi,
        "n_kondisi_total": dasar["n_kondisi_total"],
        "n_kondisi_pakai": int(len(no_kond)),
        "deteksi_min_pakai": float(det_kond.min()),
        "mu_train": mu.squeeze((0, 1)).astype(np.float32),
        "std_train": std.squeeze((0, 1)).astype(np.float32),
        "partisipan_train": part_klip[mask_tr],
        "partisipan_val": part_klip[mask_va],
        "partisipan_test": part_klip[mask_te],
        "no_kondisi_train": no_klip[mask_tr],
        "no_kondisi_val": no_klip[mask_va],
        "no_kondisi_test": no_klip[mask_te],
    }
    return X_train, y_train, X_val, y_val, X_test, y_test, meta


def muat(koreksi: bool | None = None) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Antarmuka baku starter untuk evaluate.py, baseline.py, dan seluruh models/<nim>/run.py."""
    X_train, y_train, X_val, y_val, X_test, y_test, _ = muat_dengan_meta(koreksi=koreksi)
    return X_train, y_train, X_val, y_val, X_test, y_test


def muat_lopo_non_uji(val_partisipan: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validasi silang Leave-One-Participant-Out pada 6 partisipan non-uji (P01-P06).

    Data uji holdout (P07-P08) TIDAK PERNAH dimasukkan ke latih maupun validasi LOPO.
    Normalisasi z-score dihitung ulang murni dari 5 partisipan latih tiap lipatan.
    """
    if val_partisipan not in PARTISIPAN_NON_UJI:
        raise ValueError(
            f"Partisipan LOPO harus salah satu dari {PARTISIPAN_NON_UJI} "
            f"(dilarang menyentuh holdout {PARTISIPAN_UJI}), diterima: {val_partisipan}"
        )
    dasar = _muat_kondisi_dasar(koreksi=True)
    X_klip, idx_asal = buat_jendela_geser(
        dasar["X_kond"], panjang_jendela=PANJANG_KLIP, langkah=LANGKAH_KLIP
    )
    y_klip = dasar["y_kond"][idx_asal]
    part_klip = dasar["part_kond"][idx_asal]

    latih_ids = [p for p in PARTISIPAN_NON_UJI if p != val_partisipan]
    m_tr = np.isin(part_klip, latih_ids)
    m_va = part_klip == val_partisipan

    X_tr = X_klip[m_tr].astype(np.float32)
    y_tr = y_klip[m_tr].astype(np.int64)
    X_va = X_klip[m_va].astype(np.float32)
    y_va = y_klip[m_va].astype(np.int64)

    mu = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    X_tr = ((X_tr - mu) / std).astype(np.float32)
    X_va = ((X_va - mu) / std).astype(np.float32)
    return X_tr, y_tr, X_va, y_va
