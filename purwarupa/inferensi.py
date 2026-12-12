"""Skrip Inferensi Purwarupa B-min Tim 7 (ONNX Klasifikasi + Hitung Repetisi Pose R1 — #27).

Penggunaan:
    python purwarupa/inferensi.py --kondisi 3 6 43 45 47
    python purwarupa/inferensi.py --semua-validasi

Memuat ``purwarupa/model_klasifikasi.onnx`` dan ``purwarupa/normalisasi.json`` tanpa
memerlukan pelatihan ulang maupun PyTorch saat inferensi. Mengembalikan:
1. Prediksi jenis latihan (4 kelas) beserta tingkat kepercayaan & latensi ONNX CPU (ms).
2. Prediksi jumlah repetisi menggunakan aturan deteksi puncak adaptif (R1).

Catatan privasi & protokol:
- Hanya membaca urutan fitur pose 36 dimensi (tanpa citra wajah).
- Menolak nomor kondisi milik partisipan holdout uji (P07-P08) secara bawaan.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.protokol import data  # noqa: E402
from src.protokol.pemotong_jendela import buat_jendela_geser  # noqa: E402
from src.tim import hitung_repetisi as hr  # noqa: E402


class PurwarupaBMin:
    """Mesin inferensi hibrida B-min: klasifikasi ONNX + penghitung repetisi pose R1."""

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder or (AKAR / "purwarupa")
        self.onnx_path = self.folder / "model_klasifikasi.onnx"
        self.norm_path = self.folder / "normalisasi.json"
        if not (self.onnx_path.exists() and self.norm_path.exists()):
            raise FileNotFoundError(
                f"Artefak purwarupa belum lengkap di {self.folder}. Jalankan python purwarupa/ekspor_bmin.py dulu."
            )
        self.meta = json.loads(self.norm_path.read_text("utf-8"))
        self.nama_kelas = tuple(self.meta["nama_kelas"])
        self.nama_fitur = tuple(self.meta["nama_fitur"])
        self.mu = np.asarray(self.meta["mu_train"], dtype=np.float32)[None, None, :]
        self.std = np.asarray(self.meta["std_train"], dtype=np.float32)[None, None, :]
        self.sess = ort.InferenceSession(str(self.onnx_path), providers=["CPUExecutionProvider"])

    def prediksi_sekuens(self, X_pose_raw: np.ndarray) -> dict:
        """Prediksi jenis latihan + jumlah repetisi dari urutan fitur pose [T, 36] (T >= 40)."""
        arr = np.asarray(X_pose_raw, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 36 or arr.shape[0] < 40:
            raise ValueError(f"Masukan harus [T>=40, 36], diterima {arr.shape}")

        klip, _ = buat_jendela_geser(arr[None, :, :], panjang_jendela=40, langkah=20)
        klip_norm = ((klip - self.mu) / self.std).astype(np.float32)

        t0 = time.perf_counter()
        logits = self.sess.run(["logits"], {"pose_clip": klip_norm})[0]
        lat_cls_ms = (time.perf_counter() - t0) * 1000.0

        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs = probs / probs.sum(axis=1, keepdims=True)
        suara = np.bincount(logits.argmax(axis=1), minlength=len(self.nama_kelas))
        idx_cls = int(suara.argmax())
        kelas = self.nama_kelas[idx_cls]
        kepercayaan = float(probs[:, idx_cls].mean())

        t1 = time.perf_counter()
        rep = hr.hitung_repetisi_r1(arr, self.nama_fitur, kelas)
        lat_rep_ms = (time.perf_counter() - t1) * 1000.0

        return {
            "prediksi_kelas": kelas,
            "kepercayaan": round(kepercayaan, 4),
            "voting_klip": f"{int(suara[idx_cls])}/{len(klip)}",
            "hitungan_repetisi": int(rep["jumlah"]),
            "sinyal_repetisi": rep["sinyal"],
            "latensi_klasifikasi_ms": round(lat_cls_ms, 3),
            "latensi_repetisi_ms": round(lat_rep_ms, 3),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kondisi", type=int, nargs="+", default=[3, 6, 43, 45, 47])
    ap.add_argument("--semua-validasi", action="store_true")
    a = ap.parse_args()

    mesin = PurwarupaBMin()
    with np.load(AKAR / "data" / "pose_sesi_16nov.npz", allow_pickle=True) as d:
        X_all = d["X_fitur_36"].astype(np.float32)
        no_all = d["no"].astype(np.int64)
        part_all = d["partisipan"].astype(str)
        lat_all = d["latihan"].astype(str)
    peta = {int(n): i for i, n in enumerate(no_all.tolist())}

    acuan_map = {}
    acuan_path = AKAR / "data" / "acuan_hitungan.csv"
    if acuan_path.exists():
        with acuan_path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                acuan_map[int(r["no"])] = float(r["acuan_audit_kurva"])

    daftar_no = (
        [int(n) for n, p in zip(no_all.tolist(), part_all.tolist()) if p in data.PARTISIPAN_VAL and (n - 1) % 8 <= 6]
        if a.semua_validasi
        else a.kondisi
    )

    print(
        f"Purwarupa B-min: {mesin.meta['nama_model']} | "
        f"ONNX={mesin.onnx_path.stat().st_size / 1024.0:.2f} KB | data_hash={mesin.meta['data_hash']}"
    )
    print("| No | Partisipan | Label Asli | Prediksi Kelas | Voting | Kepercayaan | Hitungan R1 | Acuan | Latensi Cls+Rep (ms) |")
    print("|---:|---|---|---|---|---:|---:|---:|---:|")
    for no in daftar_no:
        i = peta[no]
        part = str(part_all[i])
        if part in data.PARTISIPAN_UJI:
            raise SystemExit(f"DITOLAK: Kondisi #{no} milik holdout {part} tersegel di Sprint 2!")
        X_180 = X_all[i, data.IDX_AWAL_JENDELA : data.IDX_AKHIR_JENDELA, :]
        res = mesin.prediksi_sekuens(X_180)
        ac = acuan_map.get(no)
        ac_txt = f"{ac:.0f}" if ac is not None else "-"
        tot_ms = res["latensi_klasifikasi_ms"] + res["latensi_repetisi_ms"]
        print(
            f"| #{no} | {part} | {lat_all[i]} | {res['prediksi_kelas']} | {res['voting_klip']} | "
            f"{res['kepercayaan']:.4f} | {res['hitungan_repetisi']} | {ac_txt} | {tot_ms:.2f} |"
        )


if __name__ == "__main__":
    main()
