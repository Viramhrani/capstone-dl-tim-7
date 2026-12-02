"""Skrip ekstraksi pose 33 titik MediaPipe dari arsip asli Meja 5 Volt Tim 7.

Membaca (read-only) folder sesi komputer meja (label.csv) dan folder rekaman web
kamera (kamera_index.csv + kamera/*.jpg), menerapkan koreksi pergeseran waktu
sistematis (+27,5 detik), mengekstrak 33 titik pose MediaPipe, lalu menghitung
36 fitur biomekanik sendi tubuh atas yang disimpan ke ``data/pose_sesi_16nov.npz``.

Contoh penggunaan:
    python -m src.protokol.ekstrak_pose \
        --sesi ../tim07_sesi-20261116-155014/sesi-20261116-155014 \
        --web  ../tim07_web-20261116-155020-4dc5 \
        --out  data/pose_sesi_16nov.npz
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
N_GRID = 200  # 20,0 detik @ 10 fps (0.0, 0.1, ..., 19.9 s)
KELAS_URUT = (
    "angkat kedua lengan",
    "peregangan pergelangan",
    "putar bahu",
    "putar leher pelan",
)

_DETECTOR = None


def _init_worker(model_path_str: str) -> None:
    global _DETECTOR
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    base_options = mp_python.BaseOptions(model_asset_path=model_path_str)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
    )
    _DETECTOR = vision.PoseLandmarker.create_from_options(options)


def _sudut_2d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Sudut (radian) pada titik b dari vektor ba dan bc untuk sekuens [T, 2]."""
    v1 = a - b
    v2 = c - b
    n1 = np.linalg.norm(v1, axis=-1) + 1e-6
    n2 = np.linalg.norm(v2, axis=-1) + 1e-6
    cos_val = np.clip(np.sum(v1 * v2, axis=-1) / (n1 * n2), -1.0, 1.0)
    return np.arccos(cos_val).astype(np.float32)


def hitung_fitur_36(lm: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Menurunkan 36 fitur biomekanik sendi tubuh atas dari tensor landmark [T, 33, 4]."""
    xy = lm[:, :, :2]
    mid_sh = 0.5 * (xy[:, 11, :] + xy[:, 12, :])
    mid_hip = 0.5 * (xy[:, 23, :] + xy[:, 24, :])
    sh_w = np.linalg.norm(xy[:, 11, :] - xy[:, 12, :], axis=-1, keepdims=True) + 1e-6

    titik_kunci = [
        (0, "hidung"),
        (7, "telinga_L"),
        (8, "telinga_R"),
        (11, "bahu_L"),
        (12, "bahu_R"),
        (13, "siku_L"),
        (14, "siku_R"),
        (15, "pergelangan_L"),
        (16, "pergelangan_R"),
        (19, "telunjuk_L"),
        (20, "telunjuk_R"),
    ]
    feats: list[np.ndarray] = []
    names: list[str] = []
    for idx, nm in titik_kunci:
        rel = (xy[:, idx, :] - mid_sh) / sh_w
        feats.extend([rel[:, 0], rel[:, 1]])
        names.extend([f"{nm}_dx", f"{nm}_dy"])

    feats.append((xy[:, 17, 1] - xy[:, 15, 1]) / sh_w[:, 0])
    names.append("kelingking_L_rel_dy")
    feats.append((xy[:, 18, 1] - xy[:, 16, 1]) / sh_w[:, 0])
    names.append("kelingking_R_rel_dy")

    sudut_spec = [
        ("sudut_siku_L", 11, 13, 15),
        ("sudut_siku_R", 12, 14, 16),
        ("sudut_bahu_L", 23, 11, 13),
        ("sudut_bahu_R", 24, 12, 14),
        ("sudut_pergelangan_L", 13, 15, 19),
        ("sudut_pergelangan_R", 14, 16, 20),
        ("sudut_telapak_L", 17, 15, 19),
        ("sudut_telapak_R", 18, 16, 20),
    ]
    for nm, ia, ib, ic in sudut_spec:
        feats.append(_sudut_2d(xy[:, ia], xy[:, ib], xy[:, ic]))
        names.append(nm)

    mid_ear = 0.5 * (xy[:, 7, :] + xy[:, 8, :])
    ear_d = np.linalg.norm(xy[:, 7, :] - xy[:, 8, :], axis=-1) + 1e-6
    feats.append((xy[:, 0, 0] - mid_ear[:, 0]) / ear_d)
    names.append("kepala_yaw")
    feats.append((xy[:, 0, 1] - mid_ear[:, 1]) / sh_w[:, 0])
    names.append("kepala_pitch")
    feats.append((xy[:, 7, 1] - xy[:, 8, 1]) / ear_d)
    names.append("kepala_roll")
    feats.append((mid_sh[:, 1] - mid_hip[:, 1]) / sh_w[:, 0])
    names.append("tinggi_bahu_rel_pinggul")

    return np.stack(feats, axis=-1).astype(np.float32), names


def _proses_kondisi(task: dict) -> dict:
    import mediapipe as mp

    kam_dir = Path(task["kam_dir"])
    files = task["files"]
    ftimes = np.array(task["ftimes"], dtype=np.float64)
    t_start = float(task["t_start_c"])

    raw = np.full((len(files), 33, 4), np.nan, dtype=np.float32)
    detected = 0
    for i, fn in enumerate(files):
        mp_img = mp.Image.create_from_file(str(kam_dir / fn))
        res = _DETECTOR.detect(mp_img)
        if res.pose_landmarks and len(res.pose_landmarks) > 0:
            detected += 1
            for j, l in enumerate(res.pose_landmarks[0]):
                raw[i, j, :] = (l.x, l.y, l.z, l.visibility)

    t_rel = ftimes - t_start
    _, uniq_idx = np.unique(t_rel, return_index=True)
    t_u = t_rel[uniq_idx]
    raw_u = raw[uniq_idx]

    grid = np.arange(N_GRID, dtype=np.float64) * 0.1
    lm_200 = np.zeros((N_GRID, 33, 4), dtype=np.float32)
    for j in range(33):
        for c in range(4):
            vals = raw_u[:, j, c]
            ok = np.isfinite(vals)
            if ok.any():
                lm_200[:, j, c] = np.interp(grid, t_u[ok], vals[ok]).astype(np.float32)

    X36, feat_names = hitung_fitur_36(lm_200)
    vis_atas = float(lm_200[:, [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24], 3].mean())
    return {
        "no": task["no"],
        "lm_200": lm_200,
        "X36": X36,
        "feat_names": feat_names,
        "n_raw": len(files),
        "det_pct": 100.0 * detected / max(1, len(files)),
        "vis_atas": vis_atas,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sesi", required=True, help="Folder sesi komputer meja berisi label.csv")
    ap.add_argument("--web", required=True, help="Folder rekaman web berisi kamera_index.csv & kamera/")
    ap.add_argument("--out", default="data/pose_sesi_16nov.npz")
    ap.add_argument("--model", default="data/pose_landmarker_lite.task")
    ap.add_argument("--offset", type=float, default=27.5, help="Koreksi geser waktu (detik)")
    ap.add_argument("--min-frame", type=int, default=180, help="Batas minimum frame per kondisi utuh")
    a = ap.parse_args()

    sesi_dir = Path(a.sesi)
    web_dir = Path(a.web)
    kam_dir = web_dir / "kamera"
    model_path = Path(a.model)
    if not model_path.is_absolute():
        model_path = AKAR / model_path
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, model_path)

    with (sesi_dir / "label.csv").open("r", encoding="utf-8", newline="") as f:
        lrows = list(csv.DictReader(f))
    with (web_dir / "kamera_index.csv").open("r", encoding="utf-8", newline="") as f:
        krows = list(csv.DictReader(f))

    kfiles = [r["berkas"] for r in krows]
    kt = [float(r["t_host"]) for r in krows]

    tasks = []
    for r in lrows:
        ts_c = float(r["t_mulai_host"]) + a.offset
        te_c = float(r["t_selesai_host"]) + a.offset
        lo = bisect.bisect_left(kt, ts_c)
        hi = bisect.bisect_right(kt, te_c)
        if hi - lo < a.min_frame:
            continue
        tasks.append({
            "no": int(r["no"]),
            "blok": int(r["blok"]),
            "partisipan": r["partisipan"],
            "latihan": r["latihan"],
            "ulangan": int(r["ulangan"]),
            "t_start_c": ts_c,
            "kam_dir": str(kam_dir),
            "files": kfiles[lo:hi],
            "ftimes": kt[lo:hi],
        })

    n_workers = min(4, max(1, (os.cpu_count() or 2) // 2))
    t0 = time.time()
    hasil = {}
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker, initargs=(str(model_path),)) as ex:
        for fut in as_completed([ex.submit(_proses_kondisi, t) for t in tasks]):
            res = fut.result()
            hasil[res["no"]] = res

    ordered = sorted(tasks, key=lambda x: x["no"])
    out_path = Path(a.out)
    if not out_path.is_absolute():
        out_path = AKAR / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_path,
        landmarks_200=np.stack([hasil[t["no"]]["lm_200"] for t in ordered], axis=0),
        X_fitur_36=np.stack([hasil[t["no"]]["X36"] for t in ordered], axis=0),
        no=np.array([t["no"] for t in ordered], dtype=np.int64),
        blok=np.array([t["blok"] for t in ordered], dtype=np.int64),
        partisipan=np.array([t["partisipan"] for t in ordered]),
        latihan=np.array([t["latihan"] for t in ordered]),
        y_kelas=np.array([KELAS_URUT.index(t["latihan"]) for t in ordered], dtype=np.int64),
        nama_kelas=np.array(KELAS_URUT),
        ulangan=np.array([t["ulangan"] for t in ordered], dtype=np.int64),
        offset_detik=np.float32(a.offset),
        jumlah_frame_asli=np.array([hasil[t["no"]]["n_raw"] for t in ordered], dtype=np.int64),
        deteksi_persen=np.array([hasil[t["no"]]["det_pct"] for t in ordered], dtype=np.float32),
        visibility_atas=np.array([hasil[t["no"]]["vis_atas"] for t in ordered], dtype=np.float32),
        nama_fitur_36=np.array(hasil[ordered[0]["no"]]["feat_names"]),
    )
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"Tersimpan {out_path} ({len(ordered)} kondisi, {time.time() - t0:.1f}s, SHA-256={sha})")


if __name__ == "__main__":
    main()
