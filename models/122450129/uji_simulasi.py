"""Uji asap kerangka CNN pada data simulasi klasifikasi 4 kelas (Backlog #12).

Membuat dataset pose sintetis 63 kondisi (8 partisipan) + label_sesi_16nov.csv
di direktori sementara lalu menjalankan ``models/122450129/run.py --seed 1``.
Data asli di ``data/`` dan hasil asli di ``results/`` tidak disentuh.

Penggunaan:
    python models/122450129/uji_simulasi.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
NIM = "122450129"
KELAS = (
    "angkat kedua lengan",
    "peregangan pergelangan",
    "putar bahu",
    "putar leher pelan",
)


def buat_data_simulasi(root: Path, seed: int = 1007) -> None:
    rng = np.random.default_rng(seed)
    n, t, c = 63, 200, 36
    partisipan = np.array([f"P{(i // 8) + 1:02d}" for i in range(n)])
    no = np.arange(1, n + 1, dtype=np.int64)
    blok = (no - 1) // 8 + 1
    y_kelas = np.array([i % 4 for i in range(n)], dtype=np.int64)
    latihan = np.array([KELAS[k] for k in y_kelas])
    ulangan = np.array([1 if (i % 8) < 4 else 2 for i in range(n)], dtype=np.int64)

    waktu = np.arange(t, dtype=np.float32) / 10.0
    X = np.empty((n, t, c), dtype=np.float32)
    for i in range(n):
        k = int(y_kelas[i])
        f_dasar = 0.4 + 0.15 * k
        sinyal = rng.normal(0.0, 0.15, size=(t, c)).astype(np.float32)
        # Pola khas per kelas di kanal berbeda agar terpisahkan secara sintetis
        sinyal[:, k * 8 : (k + 1) * 8] += (1.2 * np.sin(2 * np.pi * f_dasar * waktu)[:, None])
        X[i] = sinyal

    (root / "data").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        root / "data" / "pose_sesi_16nov.npz",
        X_fitur_36=X,
        landmarks_200=np.zeros((n, t, 33, 4), dtype=np.float32),
        no=no,
        blok=blok,
        partisipan=partisipan,
        latihan=latihan,
        y_kelas=y_kelas,
        nama_kelas=np.array(KELAS),
        ulangan=ulangan,
        deteksi_persen=np.full(n, 100.0, dtype=np.float32),
        visibility_atas=np.full(n, 0.99, dtype=np.float32),
        nama_fitur_36=np.array([f"f{j}" for j in range(c)]),
    )
    with (root / "data" / "label_sesi_16nov.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["no", "blok", "partisipan", "latihan", "ulangan"])
        for i in range(n):
            w.writerow([int(no[i]), int(blok[i]), str(partisipan[i]), str(latihan[i]), int(ulangan[i])])
    manifest = {
        "sumber": "simulasi lokal uji kerangka CNN klasifikasi 4 kelas",
        "berkas": ["data/label_sesi_16nov.csv", "data/pose_sesi_16nov.npz"],
        "catatan": "Data sintetis sementara untuk uji asap #12.",
    }
    (root / "data" / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()

    root = Path(tempfile.mkdtemp(prefix="cnn_simulasi_klas_"))
    try:
        shutil.copytree(AKAR / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__"))
        tujuan = root / "models" / NIM
        tujuan.mkdir(parents=True, exist_ok=True)
        shutil.copy2(AKAR / "models" / NIM / "run.py", tujuan / "run.py")
        buat_data_simulasi(root)

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        perintah = [sys.executable, "models/122450129/run.py", "--seed", "1"]
        hasil = subprocess.run(perintah, cwd=root, env=env, capture_output=True, text=True, encoding="utf-8", timeout=300)
        print(hasil.stdout.strip())
        if hasil.returncode != 0:
            raise SystemExit(f"run.py gagal:\n{hasil.stderr}")

        m = json.loads((root / "results" / NIM / "metrics.json").read_text(encoding="utf-8"))
        pred = np.load(root / "results" / NIM / "pred_val.npy")
        assert pred.shape == (112,), f"Shape prediksi tak sesuai: {pred.shape}"
        assert m["n_test"] == 0 and m["n_val"] == 112
        print(
            f"PASS uji simulasi klasifikasi: val_macro_f1={m['metrik']['val_macro_f1']:.4f} "
            f"val_acc={m['metrik']['val_acc']:.4f} pred_shape={pred.shape} data_hash={m['data_hash']}"
        )
    finally:
        if not a.keep:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
