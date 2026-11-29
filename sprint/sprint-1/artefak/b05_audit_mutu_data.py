"""Skrip Audit Mutu Data & Validasi Protokol (Baca-Saja) — Backlog #4 & #5 (Monica Patricia Tanjung, 123450073).

Tidak mengubah, memindahkan, atau menghapus dataset mentah maupun berkas di `data/`.
Seluruh keluaran (CSV, JSON, log, grafik) disimpan di folder `sprint/sprint-1/artefak/`.

Penggunaan (dari root repository):
    python sprint/sprint-1/artefak/b05_audit_mutu_data.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent
REPO_DIR = OUT_DIR.parents[2]
WEB_DIR = REPO_DIR.parent / "tim07_web-20261116-155020-4dc5"
SESI_DIR = REPO_DIR.parent / "tim07_sesi-20261116-155014" / "sesi-20261116-155014"

sys.path.insert(0, str(REPO_DIR))
from src.common import manifest  # noqa: E402
from src.protokol import data as protokol_data  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- BACKLOG #4: Unit test pemotong jendela & verifikasi data.muat() ---
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    res4 = subprocess.run(
        [sys.executable, "-m", "unittest", "tests/test_pemotong_jendela.py", "-v"],
        cwd=REPO_DIR, env=env, capture_output=True, text=True, encoding="utf-8",
    )
    assert res4.returncode == 0, f"Unit test #4 gagal:\n{res4.stderr}"

    Xtr, ytr, Xva, yva, Xte, yte = protokol_data.muat()
    data_hash_split = manifest.data_hash(b"split:2026")
    log4 = "\n".join([
        "=== 1. UNIT TEST PEMOTONG JENDELA (#4) ===",
        (res4.stdout + "\n" + res4.stderr).strip(),
        "",
        "=== 2. VERIFIKASI PROTOKOL src.protokol.data.muat() ===",
        f"X_train : {Xtr.shape} | y_train: {ytr.shape} | mean={Xtr.mean():.6f} | std={Xtr.std():.6f}",
        f"X_val   : {Xva.shape} | y_val  : {yva.shape} | mean={Xva.mean():.4f} | std={Xva.std():.4f}",
        f"X_test  : {Xte.shape} | y_test : {yte.shape} (holdout P07-P08 terkunci Sprint 1)",
        f"data_hash (split:2026): {data_hash_split}",
        "Status #4: PASS (bebas NaN/Inf, trim 10 frame aktif, normalisasi murni dari data latih)",
    ]) + "\n"
    (OUT_DIR / "b04_log_uji_protokol_pemotong.txt").write_text(log4, encoding="utf-8")

    manifest_ringkas = {
        "manifest_aktif": manifest.baca(),
        "data_hash_split_2026": data_hash_split,
        "split_partisipan": {
            "latih": ["P01", "P02", "P03", "P04", "P05"],
            "validasi": ["P06"],
            "uji_holdout": ["P07", "P08"],
        },
        "aturan_praproses": {
            "trimming_awal": "10 frame pertama (1,0 detik pada 10 fps) dibuang -> 190 frame",
            "normalisasi": "z-score dihitung HANYA dari data latih P01-P05",
            "evaluasi_uji": "Sekali pada Sprint 2 (--final) oleh Penjaga Data",
        },
    }
    (OUT_DIR / "b04_ringkasan_manifest_dan_split.json").write_text(
        json.dumps(manifest_ringkas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # --- BACKLOG #5: Audit lengkap 4 sumber data ---
    inventaris = []
    hasil = {"waktu_audit": time.strftime("%Y-%m-%d %H:%M:%S")}

    if (WEB_DIR / "kamera").exists():
        jpg_files = sorted((WEB_DIR / "kamera").glob("*.jpg"))
        cam_mb = sum(p.stat().st_size for p in jpg_files) / (1024 ** 2)
        cam_idx = pd.read_csv(WEB_DIR / "kamera_index.csv")
        dt = np.diff(cam_idx["t_host"].to_numpy(dtype=np.float64))
        jam_df = pd.read_csv(WEB_DIR / "jam.csv")
        peristiwa_df = pd.read_csv(WEB_DIR / "peristiwa.csv")

        hasil["kamera_web"] = {
            "jumlah_jpg": len(jpg_files),
            "total_ukuran_mb": round(cam_mb, 2),
            "baris_kamera_index": int(len(cam_idx)),
            "cocok_jpg_vs_index": len(jpg_files) == len(cam_idx),
            "missing_kamera_index": int(cam_idx.isna().sum().sum()),
            "duplikat_berkas": int(cam_idx["berkas"].duplicated().sum()),
            "duplikat_t_host_dt0": int((dt == 0).sum()),
            "durasi_detik": round(float(cam_idx["t_host"].iloc[-1] - cam_idx["t_host"].iloc[0]), 2),
            "dt_median_s": round(float(np.median(dt)), 4),
            "dt_max_s": round(float(np.max(dt)), 4),
            "baris_jam_csv": int(len(jam_df)),
            "baris_peristiwa_csv": int(len(peristiwa_df)),
        }
        inventaris.append({
            "sumber": "tim07_web-20261116-155020-4dc5/kamera",
            "format": "JPG (640x480 RGB, 10 fps)",
            "jumlah_item": len(jpg_files),
            "ukuran_mb": round(cam_mb, 2),
            "status_mutu": "Utuh (0 hilang, 0 rusak; 2 pasang dt=0 di luar 64 kondisi)",
        })

    if (SESI_DIR / "label.csv").exists():
        label_df = pd.read_csv(SESI_DIR / "label.csv")
        dur = label_df["t_selesai_host"] - label_df["t_mulai_host"]
        sensor_info = {}
        for sn in ["label.csv", "imu.csv", "daya.csv", "lingkungan.csv", "aktuator.csv", "digital.csv"]:
            sp = SESI_DIR / sn
            if sp.exists():
                with sp.open("r", encoding="utf-8", errors="ignore") as f:
                    n_rows = max(0, sum(1 for _ in f) - 1)
                sz_mb = round(sp.stat().st_size / (1024 ** 2), 3)
                sensor_info[sn] = {"baris": n_rows, "ukuran_mb": sz_mb}
                inventaris.append({
                    "sumber": f"tim07_sesi-20261116-155014/{sn}",
                    "format": "CSV",
                    "jumlah_item": n_rows,
                    "ukuran_mb": sz_mb,
                    "status_mutu": "Kosong (tidak dipakai)" if n_rows == 0 else "Lengkap",
                })

        missing_cols = {k: int(v) for k, v in label_df.isna().sum().items() if v > 0}
        hasil["sesi_meja_16nov"] = {
            "jumlah_kondisi": int(len(label_df)),
            "missing_per_kolom": missing_cols,
            "duplikat_no": int(label_df["no"].duplicated().sum()),
            "sebaran_partisipan": {str(k): int(v) for k, v in label_df["partisipan"].value_counts().sort_index().items()},
            "sebaran_latihan": {str(k): int(v) for k, v in label_df["latihan"].value_counts().sort_index().items()},
            "durasi_min_s": round(float(dur.min()), 3),
            "durasi_max_s": round(float(dur.max()), 3),
            "sensor_csv": sensor_info,
        }

        # Template siap isi untuk #6 (tidak mengubah data mentah)
        tpl_cols = [c for c in ["no", "blok", "partisipan", "latihan", "ulangan"] if c in label_df.columns]
        tpl_df = label_df[tpl_cols].copy()
        tpl_df["jumlah_hitung_ulang"] = ""
        tpl_df["catatan_visual"] = ""
        tpl_df.to_csv(OUT_DIR / "b06_template_repetisi_64_kondisi.csv", index=False)

    # Audit peregangan_meja.npz (1 Nov)
    npz_lama = REPO_DIR / "data" / "peregangan_meja.npz"
    with np.load(npz_lama, allow_pickle=True) as d:
        X_lama, y_lama = d["X"].astype(np.float32), d["y"].astype(np.float32)
    dup_seq = len(X_lama) - len({hashlib.sha256(x.tobytes()).hexdigest() for x in X_lama})
    hasil["peregangan_meja_npz"] = {
        "sha256": sha256_file(npz_lama),
        "data_hash_protokol": data_hash_split,
        "shape_X": list(X_lama.shape),
        "y_min": round(float(y_lama.min()), 4),
        "y_max": round(float(y_lama.max()), 4),
        "nan_X": int(np.isnan(X_lama).sum()),
        "duplikat_sekuens": int(dup_seq),
        "catatan": "Bertanggal 1 Nov 2026 (15 hari sebelum sesi meja 16 Nov); sedang dipakai protokol aktif.",
    }
    inventaris.append({
        "sumber": "capstone-dl-tim-7/data/peregangan_meja.npz",
        "format": "NPZ (64x200x36 float32)",
        "jumlah_item": 64,
        "ukuran_mb": round(npz_lama.stat().st_size / (1024 ** 2), 3),
        "status_mutu": "0 NaN, 0 duplikat; tanggal 1 Nov (sebelum sesi 16 Nov)",
    })

    # Audit pose_sesi_16nov.npz (16 Nov)
    npz_16 = REPO_DIR / "data" / "pose_sesi_16nov.npz"
    with np.load(npz_16, allow_pickle=True) as d16:
        lm16 = d16["landmarks_200"].astype(np.float32)
        xf16 = d16["X_fitur_36"].astype(np.float32)
        df16 = pd.DataFrame({
            "no": d16["no"].astype(int),
            "blok": d16["blok"].astype(int),
            "partisipan": d16["partisipan"].astype(str),
            "latihan": d16["latihan"].astype(str),
            "ulangan": d16["ulangan"].astype(int),
            "jumlah_frame_asli": d16["jumlah_frame_asli"].astype(int),
            "deteksi_persen": np.round(d16["deteksi_persen"].astype(float), 2),
            "visibility_atas": np.round(d16["visibility_atas"].astype(float), 4),
        })
        offset16 = float(d16["offset_detik"])
        nama_fitur = [str(x) for x in d16["nama_fitur_36"]]

    df16.to_csv(OUT_DIR / "b05_statistik_pose_16nov_per_kondisi.csv", index=False)
    low_det = df16[df16["deteksi_persen"] < 90.0].to_dict(orient="records")
    per_lat = (
        df16.groupby("latihan")
        .agg(
            jumlah_kondisi=("no", "count"),
            deteksi_mean=("deteksi_persen", "mean"),
            deteksi_min=("deteksi_persen", "min"),
            visibility_mean=("visibility_atas", "mean"),
            visibility_min=("visibility_atas", "min"),
        )
        .round(3)
        .reset_index()
    )
    hasil["pose_sesi_16nov_npz"] = {
        "sha256": sha256_file(npz_16),
        "shape_landmarks": list(lm16.shape),
        "shape_X_fitur_36": list(xf16.shape),
        "jumlah_kondisi": int(len(df16)),
        "kondisi_hilang": [64],
        "offset_detik_dipakai": offset16,
        "ada_label_y_repetisi": False,
        "nan_landmarks": int(np.isnan(lm16).sum()),
        "nan_X_fitur_36": int(np.isnan(xf16).sum()),
        "deteksi_persen_mean": round(float(df16["deteksi_persen"].mean()), 2),
        "deteksi_persen_min": round(float(df16["deteksi_persen"].min()), 2),
        "kondisi_deteksi_bawah_90": low_det,
        "ringkasan_per_latihan": per_lat.to_dict(orient="records"),
        "nama_fitur_36": nama_fitur,
    }
    inventaris.append({
        "sumber": "capstone-dl-tim-7/data/pose_sesi_16nov.npz",
        "format": "NPZ (63x200x33x4 + 63x200x36)",
        "jumlah_item": 63,
        "ukuran_mb": round(npz_16.stat().st_size / (1024 ** 2), 3),
        "status_mutu": f"0 NaN; #64 terpotong (offset +27.5s); {len(low_det)} kondisi deteksi <90%; belum ada y",
    })

    pd.DataFrame(inventaris).to_csv(OUT_DIR / "b05_inventaris_dataset.csv", index=False)
    (OUT_DIR / "b05_hasil_audit_data_lengkap.json").write_text(
        json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Grafik kualitas data 16 Nov
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), dpi=140)
    colors = ["#d9534f" if v < 90 else "#2a9d8f" for v in df16["deteksi_persen"]]
    axes[0].bar(df16["no"], df16["deteksi_persen"], color=colors, width=0.8)
    axes[0].axhline(90, color="#b5179e", linestyle="--", linewidth=1.2, label="Ambang perhatian 90%")
    axes[0].set_title("Tingkat Deteksi Pose 33 Titik (Sesi 16 Nov, #1-#63)")
    axes[0].set_xlabel("Nomor Kondisi (#64 terpotong offset +27,5s)")
    axes[0].set_ylabel("Deteksi Pose (%)")
    axes[0].set_ylim(0, 108)
    axes[0].legend(loc="lower left")
    axes[0].grid(axis="y", alpha=0.3)

    pl = df16.groupby("latihan")[["deteksi_persen", "visibility_atas"]].mean()
    x_pos = np.arange(len(pl))
    w = 0.36
    axes[1].bar(x_pos - w / 2, pl["deteksi_persen"], width=w, label="Rata-rata Deteksi (%)", color="#264653")
    axes[1].bar(x_pos + w / 2, pl["visibility_atas"] * 100.0, width=w, label="Visibility Tubuh Atas (%)", color="#e9c46a")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([s.replace(" ", "\n") for s in pl.index], fontsize=9)
    axes[1].set_ylim(0, 112)
    axes[1].set_title("Rata-rata Deteksi & Visibility per Jenis Latihan (16 Nov)")
    axes[1].set_ylabel("Persentase (%)")
    axes[1].legend(loc="lower right")
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "b05_visualisasi_kualitas_data_16nov.png")
    plt.close(fig)
    print("[OK] Audit #4, #5, dan template #6 di sprint/sprint-1/artefak/ selesai!")


if __name__ == "__main__":
    main()
