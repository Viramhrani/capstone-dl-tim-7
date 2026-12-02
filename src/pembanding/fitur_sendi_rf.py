"""Pembanding non-DL (Ringkasan Fitur Biomekanik + Random Forest) untuk Sprint 1 Tim 7.

Penggunaan:
    python -m src.pembanding.fitur_sendi_rf --seed 1
    python -m src.pembanding.fitur_sendi_rf --seed 1 --final   # Sprint 2, sekali untuk data uji

Pendekatan:
    Setiap klip pose [T=40, C=36] diringkas secara deterministik menjadi 5 statistik
    biomekanik per fitur (rerata, simpangan baku, rentang puncak-ke-puncak, rerata
    laju perubahan absolut antar-frame, dan rentang antarkuantil Q90-Q10) -> 180 fitur.
    Klasifikasi dilakukan dengan RandomForestClassifier tanpa jaringan saraf tiruan,
    lalu dinilai oleh penilai baku ``src.common.evaluate`` agar 100% setara dengan
    baseline dan 4 model deep learning tim.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.protokol import data  # noqa: E402

NIM = "pembanding_rf"
JALUR = "non-dl-rf"
NAMA_STAT = ("mean", "std", "ptp", "abs_diff_mean", "iqr90_10")


def ringkas_fitur_klip(X: np.ndarray) -> np.ndarray:
    """Ubah sekuens pose [N, T, C] menjadi matriks fitur biomekanik [N, 5*C]."""
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Masukan harus berdimensi 3 [N, T, C], diterima {arr.shape}")
    if arr.shape[1] < 2:
        raise ValueError(f"Panjang jendela minimal 2 frame, diterima {arr.shape[1]}")

    rata = arr.mean(axis=1)
    sd = arr.std(axis=1)
    rentang = arr.max(axis=1) - arr.min(axis=1)
    laju = np.abs(np.diff(arr, axis=1)).mean(axis=1)
    q90 = np.percentile(arr, 90, axis=1)
    q10 = np.percentile(arr, 10, axis=1)
    iqr = (q90 - q10).astype(np.float32)
    return np.concatenate([rata, sd, rentang, laju, iqr], axis=1).astype(np.float32)


def nama_fitur_ringkas(nama_fitur_dasar: tuple[str, ...]) -> list[str]:
    hasil: list[str] = []
    for stat in NAMA_STAT:
        for nama in nama_fitur_dasar:
            hasil.append(f"{nama}__{stat}")
    return hasil


def latih_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 1,
    n_estimators: int = 200,
) -> RandomForestClassifier:
    """Latih Random Forest pada fitur biomekanik ringkas (hanya dari data latih)."""
    F_tr = ringkas_fitur_klip(X_train)
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_leaf=2,
        random_state=seed,
        n_jobs=1,
    )
    clf.fit(F_tr, y_train)
    return clf


def ukur_latensi_ms(clf: RandomForestClassifier, contoh: np.ndarray, ulang: int = 50) -> float:
    x1 = contoh[:1]
    for _ in range(5):
        clf.predict(ringkas_fitur_klip(x1))
    t0 = time.perf_counter()
    for _ in range(ulang):
        clf.predict(ringkas_fitur_klip(x1))
    return (time.perf_counter() - t0) * 1000.0 / ulang


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    t0 = time.time()
    Xtr, ytr, Xva, yva, Xte, _, meta = data.muat_dengan_meta()
    clf = latih_rf(Xtr, ytr, seed=a.seed, n_estimators=a.n_estimators)

    F_va = ringkas_fitur_klip(Xva)
    pred_val = clf.predict(F_va).astype(np.int64)
    pred_test = None
    if a.final and Xte is not None:
        pred_test = clf.predict(ringkas_fitur_klip(Xte)).astype(np.int64)

    durasi = time.time() - t0
    latensi_ms = ukur_latensi_ms(clf, Xva)
    total_node = int(sum(est.tree_.node_count for est in clf.estimators_))

    nama_lengkap = nama_fitur_ringkas(meta["nama_fitur"])
    urutan_imp = np.argsort(clf.feature_importances_)[::-1][:10]
    fitur_terpenting = [
        {"fitur": nama_lengkap[int(i)], "bobot": round(float(clf.feature_importances_[int(i)]), 5)}
        for i in urutan_imp
    ]

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", pred_val)

    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
        "--pred-val", str(out / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
    ]
    if pred_test is not None:
        np.save(out / "pred_test.npy", pred_test)
        perintah += ["--pred-test", str(out / "pred_test.npy")]

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)

    acc = float((pred_val == yva).mean())
    log = {
        "model": JALUR,
        "nim": NIM,
        "seed": a.seed,
        "tugas": data.TUGAS,
        "arsitektur": f"Ringkasan 5 statistik x 36 fitur pose (180 fitur) + RandomForestClassifier({a.n_estimators} pohon, min_samples_leaf=2)",
        "parameter": total_node,
        "n_pohon": a.n_estimators,
        "latensi_ms": round(latensi_ms, 3),
        "durasi_detik": round(float(durasi), 1),
        "val_acc": round(acc, 6),
        "top_fitur_biomekanik": fitur_terpenting,
        "catatan": "Pembanding non-DL murni berbasis statistik biomekanik; data uji P07-P08 tidak dipakai.",
    }
    (out / "training_log.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Non-DL RF seed={a.seed}: val_acc={acc:.4f} node={total_node} "
        f"lat={latensi_ms:.2f}ms durasi={durasi:.1f}s"
    )


if __name__ == "__main__":
    main()
