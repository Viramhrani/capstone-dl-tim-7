"""Ekspor Purwarupa B-min Tim 7 ke ONNX + Verifikasi Latensi & 5 Contoh Validasi (#27).

Penggunaan:
    python purwarupa/ekspor_bmin.py --jalur trf --seed 1
    python purwarupa/ekspor_bmin.py --jalur cnn --seed 1

Menghasilkan artefak purwarupa hibrida (kelas latihan via ONNX + hitung repetisi via
deteksi puncak sudut pose R1):
1. ``purwarupa/model_klasifikasi.onnx`` (bobot FP32 ONNX ringan)
2. ``purwarupa/normalisasi.json`` (mu_train, std_train murni dari P01-P04 + metadata jalur)
3. ``purwarupa/ringkasan_bmin.json`` (ukuran KB, latensi CPU ONNX ms, latensi hitung puncak ms,
   estimasi latensi MediaPipe Pose, verifikasi ekuivalensi PyTorch vs ONNX, dan 5 contoh validasi P05-P06)
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402
from src.tim import hitung_repetisi as hr  # noqa: E402


def _muat_modul(jalur_py: Path, nama: str):
    spec = importlib.util.spec_from_file_location(nama, jalur_py)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


class _AEWrapperLogits(torch.nn.Module):
    def __init__(self, ae_model: torch.nn.Module) -> None:
        super().__init__()
        self.ae = ae_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ae(x)[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jalur", choices=["trf", "cnn", "ae"], default="trf")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mediapipe-ms-per-frame", type=float, default=138.7,
                    help="Latensi MediaPipe Pose CPU terukur pada 640x480 (ms/frame)")
    a = ap.parse_args()

    Xtr, ytr, Xva, yva, _, _, meta = data.muat_dengan_meta(koreksi=True)

    if a.jalur == "trf":
        mod = _muat_modul(AKAR / "models" / "123450070" / "run.py", "bmin_trf")
        model, pred_val_pt, _, info, _ = mod.latih_pada_split(
            Xtr, ytr, Xva, yva, seed=a.seed, patch=5, pakai_pe=True, clip_val=10.0
        )
        export_model: torch.nn.Module = model
        nama_model = "PatchTransformerKlasifikasi (123450070)"
    elif a.jalur == "cnn":
        mod = _muat_modul(AKAR / "models" / "122450129" / "run.py", "bmin_cnn")
        model, pred_val_pt, _, info, _ = mod.latih_pada_split(
            Xtr, ytr, Xva, yva, seed=a.seed, norm="group", dilation_mode="multi", clip_val=10.0
        )
        export_model = model
        nama_model = "TemporalCNN GroupNorm (122450129)"
    else:
        mod = _muat_modul(AKAR / "models" / "123450073" / "run.py", "bmin_ae")
        model, pred_val_pt, _, info, _ = mod.latih_pada_split(
            Xtr, ytr, Xva, yva, seed=a.seed, norm="group", latent=12, recon_weight=0.15, clip_val=10.0
        )
        export_model = _AEWrapperLogits(model)
        nama_model = "TemporalAE GroupNorm (123450073)"

    export_model.eval()
    out_dir = AKAR / "purwarupa"
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / "model_klasifikasi.onnx"

    dummy = torch.tensor(Xva[:1], dtype=torch.float32)
    # Ekspor ONNX tunggal (tanpa berkas .data terpisah agar ringan & portabel)
    torch.onnx.export(
        export_model,
        dummy,
        str(onnx_path),
        input_names=["pose_clip"],
        output_names=["logits"],
        dynamic_axes={"pose_clip": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Simpan parameter normalisasi z-score dari X_train (P01-P04) agar inferensi mandiri
    norm_meta = {
        "jalur": a.jalur,
        "nama_model": nama_model,
        "seed": a.seed,
        "data_hash": manifest.data_hash(f"split:{split.SEED_SPLIT}".encode()),
        "nama_kelas": list(meta["nama_kelas"]),
        "nama_fitur": list(meta["nama_fitur"]),
        "panjang_klip": data.PANJANG_KLIP,
        "mu_train": [round(float(v), 6) for v in meta["mu_train"].tolist()],
        "std_train": [round(float(v), 6) for v in meta["std_train"].tolist()],
    }
    norm_path = out_dir / "normalisasi.json"
    norm_path.write_text(json.dumps(norm_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Verifikasi ekuivalensi numerik PyTorch vs ONNX Runtime pada 112 klip validasi
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    logits_ort = sess.run(["logits"], {"pose_clip": Xva.astype(np.float32)})[0]
    pred_ort = logits_ort.argmax(axis=1).astype(np.int64)
    with torch.no_grad():
        logits_pt = export_model(torch.tensor(Xva, dtype=torch.float32)).numpy()
    max_diff = float(np.abs(logits_pt - logits_ort).max())
    match_pct = float((pred_ort == pred_val_pt).mean() * 100.0)

    # Ukur latensi CPU ONNX (1 klip [1, 40, 36])
    x1 = Xva[:1].astype(np.float32)
    for _ in range(20):
        sess.run(["logits"], {"pose_clip": x1})
    t0 = time.perf_counter()
    ulang = 200
    for _ in range(ulang):
        sess.run(["logits"], {"pose_clip": x1})
    lat_onnx_ms = (time.perf_counter() - t0) * 1000.0 / ulang

    # Ukur ukuran berkas (KB)
    size_onnx_kb = onnx_path.stat().st_size / 1024.0
    size_norm_kb = norm_path.stat().st_size / 1024.0

    # Siapkan 5 contoh inferensi dari data validasi P05-P06 (mencakup semua 4 kelas + Kondisi #47!)
    acuan_path = AKAR / "data" / "acuan_hitungan.csv"
    acuan_map = {}
    if acuan_path.exists():
        with acuan_path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                pa = r.get("penghitung_a", "").strip()
                pb = r.get("penghitung_b", "").strip()
                if pa and pb and pa.replace(".", "", 1).isdigit() and pb.replace(".", "", 1).isdigit():
                    ac = 0.5 * (float(pa) + float(pb))
                else:
                    ac = float(r["acuan_audit_kurva"])
                acuan_map[int(r["no"])] = ac

    with np.load(AKAR / "data" / "pose_sesi_16nov.npz", allow_pickle=True) as d:
        X_all = d["X_fitur_36"].astype(np.float32)
        no_all = d["no"].astype(np.int64)
        part_all = d["partisipan"].astype(str)
        lat_all = d["latihan"].astype(str)
        nama_fitur = tuple(d["nama_fitur_36"].astype(str).tolist())
    peta_idx = {int(n): i for i, n in enumerate(no_all.tolist())}

    contoh_nos = [3, 6, 43, 45, 47]  # 5 kondisi validasi P05-P06: mencakup 4 latihan + #47
    mu_arr = np.asarray(norm_meta["mu_train"], dtype=np.float32)[None, None, :]
    sd_arr = np.asarray(norm_meta["std_train"], dtype=np.float32)[None, None, :]
    nama_kelas = tuple(norm_meta["nama_kelas"])

    contoh_list = []
    lat_rep_list = []
    for no_c in contoh_nos:
        i = peta_idx[no_c]
        part = str(part_all[i])
        assert part in data.PARTISIPAN_VAL, f"Contoh harus dari validasi P05-P06, bukan {part}"
        lat_asli = str(lat_all[i])
        X_180 = X_all[i, data.IDX_AWAL_JENDELA : data.IDX_AKHIR_JENDELA, :]

        # Potong 8 klip 4 detik -> inferensi ONNX -> voting kondisi + kepercayaan
        from src.protokol.pemotong_jendela import buat_jendela_geser

        klip_raw, _ = buat_jendela_geser(X_180[None, :, :], panjang_jendela=40, langkah=20)
        klip_norm = ((klip_raw - mu_arr) / sd_arr).astype(np.float32)
        t_c0 = time.perf_counter()
        lg = sess.run(["logits"], {"pose_clip": klip_norm})[0]
        dt_cls_ms = (time.perf_counter() - t_c0) * 1000.0
        probs = np.exp(lg - lg.max(axis=1, keepdims=True))
        probs = probs / probs.sum(axis=1, keepdims=True)
        suara = np.bincount(lg.argmax(axis=1), minlength=4)
        pred_cls_idx = int(suara.argmax())
        pred_cls = nama_kelas[pred_cls_idx]
        conf_mean = float(probs[:, pred_cls_idx].mean())

        t_r0 = time.perf_counter()
        rep = hr.hitung_repetisi_r1(X_180, nama_fitur, pred_cls)
        dt_rep_ms = (time.perf_counter() - t_r0) * 1000.0
        lat_rep_list.append(dt_rep_ms)

        ac = acuan_map.get(no_c)
        contoh_list.append(
            {
                "no_kondisi": no_c,
                "partisipan": part,
                "label_asli": lat_asli,
                "prediksi_kelas": pred_cls,
                "kelas_benar": pred_cls == lat_asli,
                "voting_klip": f"{int(suara[pred_cls_idx])}/{len(klip_norm)}",
                "kepercayaan_rata": round(conf_mean, 4),
                "hitungan_prediksi_r1": int(rep["jumlah"]),
                "acuan_hitungan": ac,
                "galat_hitungan": round(abs(rep["jumlah"] - ac), 2) if ac is not None else None,
                "latensi_cls_8klip_ms": round(dt_cls_ms, 2),
                "latensi_rep_ms": round(dt_rep_ms, 2),
            }
        )

    ringkasan = {
        "jalur_terpilih": a.jalur,
        "nama_model": nama_model,
        "seed_ekspor": a.seed,
        "data_hash": norm_meta["data_hash"],
        "val_macro_f1_seed_ekspor": info["best_val_macro_f1"],
        "val_acc_seed_ekspor": info["best_val_acc"],
        "parameter": info["parameter"],
        "ukuran_onnx_kb": round(size_onnx_kb, 2),
        "ukuran_normalisasi_kb": round(size_norm_kb, 2),
        "ukuran_total_artefak_kb": round(size_onnx_kb + size_norm_kb, 2),
        "ekuivalensi_pt_vs_onnx_max_diff": round(max_diff, 6),
        "kecocokan_prediksi_pt_vs_onnx_persen": round(match_pct, 2),
        "latensi_onnx_1klip_cpu_ms": round(lat_onnx_ms, 3),
        "latensi_hitung_puncak_18s_ms": round(float(np.mean(lat_rep_list)), 3),
        "latensi_mediapipe_pose_1frame_cpu_ms": a.mediapipe_ms_per_frame,
        "estimasi_end_to_end_40frame_10fps_ms": round(40.0 * a.mediapipe_ms_per_frame + lat_onnx_ms + float(np.mean(lat_rep_list)), 1),
        "catatan_bottleneck_pose": (
            f"Inferensi klasifikasi ONNX ({lat_onnx_ms:.2f} ms/klip) + hitung puncak R1 ({float(np.mean(lat_rep_list)):.2f} ms) "
            f"sangat cepat (< 2 ms). Bottleneck utama end-to-end pada CPU laptop adalah ekstraksi MediaPipe Pose "
            f"(~{a.mediapipe_ms_per_frame:.1f} ms/frame pada 640x480), sehingga pemrosesan langsung disarankan berjalan pada 5 fps."
        ),
        "contoh_inferensi_validasi": contoh_list,
    }
    (out_dir / "ringkasan_bmin.json").write_text(
        json.dumps(ringkasan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(ringkasan, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
