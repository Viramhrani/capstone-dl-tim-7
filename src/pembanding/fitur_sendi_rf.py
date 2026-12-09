"""Pembanding non-DL (Ringkasan Fitur Biomekanik + Random Forest / RBF-SVM) — Tim 7 (Sprint 2, #24).

Penggunaan:
    python -m src.pembanding.fitur_sendi_rf --seed 1
    python -m src.pembanding.fitur_sendi_rf --seed 1 --fitur sudut --out-dir results/ablation_tmp
    python -m src.pembanding.fitur_sendi_rf --seed 1 --model-tipe svm --out-dir results/ablation_tmp

Pendekatan:
    Setiap klip pose [T=40, C] diringkas secara deterministik menjadi 5 statistik
    biomekanik per fitur (rerata, simpangan baku, rentang puncak-ke-puncak, rerata
    laju perubahan absolut antar-frame, dan rentang antarkuantil Q90-Q10).
    Klasifikasi dilakukan dengan RandomForestClassifier (baku) atau RBF-SVM (ablation ringan),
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
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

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


def pilih_subset_fitur(X: np.ndarray, mode: str) -> tuple[np.ndarray, tuple[int, ...]]:
    if mode == "sudut":
        idx = data.INDEKS_SUDUT_12
        return X[:, :, list(idx)], idx
    if mode == "koordinat":
        idx = data.INDEKS_KOORDINAT_24
        return X[:, :, list(idx)], idx
    idx = tuple(range(X.shape[2]))
    return X, idx


def latih_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 1,
    n_estimators: int = 200,
    class_weight: str | None = None,
) -> RandomForestClassifier:
    """Latih Random Forest pada fitur biomekanik ringkas (hanya dari data latih)."""
    F_tr = ringkas_fitur_klip(X_train)
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_leaf=2,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=1,
    )
    clf.fit(F_tr, y_train)
    return clf


def latih_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 1,
    class_weight: str | None = None,
) -> Pipeline:
    """Latih RBF-SVM ringan pada fitur biomekanik ringkas (ablation kandidat ringan non-DL)."""
    F_tr = np.clip(ringkas_fitur_klip(X_train), -15.0, 15.0)
    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svm", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight=class_weight, random_state=seed)),
        ]
    )
    clf.fit(F_tr, y_train)
    return clf


def ukur_latensi_ms(clf: Any, contoh: np.ndarray, ulang: int = 50, clip_svm: bool = False) -> float:
    x1 = contoh[:1]

    def _pred() -> None:
        f = ringkas_fitur_klip(x1)
        if clip_svm:
            f = np.clip(f, -15.0, 15.0)
        clf.predict(f)

    for _ in range(5):
        _pred()
    t0 = time.perf_counter()
    for _ in range(ulang):
        _pred()
    return (time.perf_counter() - t0) * 1000.0 / ulang


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--fitur", choices=["semua", "sudut", "koordinat"], default="semua")
    ap.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    ap.add_argument("--model-tipe", choices=["rf", "svm"], default="rf")
    ap.add_argument("--tanpa-koreksi", action="store_true", help="mode A0 sebelum koreksi 28-46s")
    ap.add_argument("--final", action="store_true", help="pengumpulan akhir saja: DILARANG di Sprint 2")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()

    t0 = time.time()
    koreksi = not a.tanpa_koreksi
    cw = None if a.class_weight == "none" else "balanced"
    Xtr_full, ytr, Xva_full, yva, Xte_full, _, meta = data.muat_dengan_meta(koreksi=koreksi)
    Xtr, idx_f = pilih_subset_fitur(Xtr_full, a.fitur)
    Xva, _ = pilih_subset_fitur(Xva_full, a.fitur)
    Xte = pilih_subset_fitur(Xte_full, a.fitur)[0] if (a.final and Xte_full is not None) else None

    if a.model_tipe == "svm":
        clf: Any = latih_svm(Xtr, ytr, seed=a.seed, class_weight=cw)
        F_va = np.clip(ringkas_fitur_klip(Xva), -15.0, 15.0)
        pred_val = clf.predict(F_va).astype(np.int64)
        pred_test = clf.predict(np.clip(ringkas_fitur_klip(Xte), -15.0, 15.0)).astype(np.int64) if Xte is not None else None
        total_node = int(clf.named_steps["svm"].support_vectors_.shape[0])
        jalur_nama = "non-dl-svm"
        fitur_terpenting: list[dict[str, Any]] = []
    else:
        clf = latih_rf(Xtr, ytr, seed=a.seed, n_estimators=a.n_estimators, class_weight=cw)
        F_va = ringkas_fitur_klip(Xva)
        pred_val = clf.predict(F_va).astype(np.int64)
        pred_test = clf.predict(ringkas_fitur_klip(Xte)).astype(np.int64) if Xte is not None else None
        total_node = int(sum(est.tree_.node_count for est in clf.estimators_))
        jalur_nama = JALUR
        nama_sub = tuple(meta["nama_fitur"][i] for i in idx_f)
        nama_lengkap = nama_fitur_ringkas(nama_sub)
        urutan_imp = np.argsort(clf.feature_importances_)[::-1][:10]
        fitur_terpenting = [
            {"fitur": nama_lengkap[int(i)], "bobot": round(float(clf.feature_importances_[int(i)]), 5)}
            for i in urutan_imp
        ]

    durasi = time.time() - t0
    latensi_ms = ukur_latensi_ms(clf, Xva, clip_svm=(a.model_tipe == "svm"))

    out = Path(a.out_dir) if a.out_dir else (AKAR / "results" / NIM)
    if not out.is_absolute():
        out = AKAR / out
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", pred_val)

    if koreksi:
        perintah = [
            sys.executable, "-m", "src.common.evaluate",
            "--nim", NIM, "--model", jalur_nama, "--seed", str(a.seed),
            "--pred-val", str(out / "pred_val.npy"),
            "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
            "--out", str(out / "metrics.json"),
        ]
        if pred_test is not None:
            np.save(out / "pred_test.npy", pred_test)
            perintah += ["--pred-test", str(out / "pred_test.npy")]

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        subprocess.run(perintah, check=True, cwd=AKAR, env=env)

    # Hitung macro-F1 untuk logging konsisten (termasuk mode A0)
    f1s = []
    for c in range(4):
        tp = int(((pred_val == c) & (yva == c)).sum())
        fp = int(((pred_val == c) & (yva != c)).sum())
        fn = int(((pred_val != c) & (yva == c)).sum())
        f1s.append(0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn))
    macro_f1 = float(np.mean(f1s))
    acc = float((pred_val == yva).mean())

    log = {
        "model": jalur_nama,
        "nim": NIM,
        "seed": a.seed,
        "tugas": data.TUGAS,
        "arsitektur": (
            f"Ringkasan 5 stat x {len(idx_f)} fitur ({5 * len(idx_f)} fitur, subset={a.fitur}, cw={a.class_weight}) + "
            + (f"RandomForestClassifier({a.n_estimators} pohon)" if a.model_tipe == "rf" else "StandardScaler + RBF-SVC(C=2.0)")
        ),
        "parameter": total_node,
        "fitur": a.fitur,
        "class_weight": a.class_weight,
        "koreksi": koreksi,
        "latensi_ms": round(latensi_ms, 3),
        "durasi_detik": round(float(durasi), 1),
        "val_macro_f1": round(macro_f1, 6),
        "val_acc": round(acc, 6),
        "top_fitur_biomekanik": fitur_terpenting,
        "catatan": "Pembanding non-DL Sprint 2 berbasis statistik biomekanik pose; data uji P07-P08 tidak dipakai.",
    }
    (out / "training_log.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"Non-DL ({jalur_nama}) seed={a.seed} [fitur={a.fitur}, cw={a.class_weight}, A1={koreksi}]: "
        f"val_F1={macro_f1:.4f} val_acc={acc:.4f} kompleksitas={total_node} "
        f"lat={latensi_ms:.2f}ms durasi={durasi:.1f}s"
    )


if __name__ == "__main__":
    main()
