"""Runner Eksperimen Ablation & LOPO-CV Sprint 2 — Tim 7 (Ruang Cerdas 5 Volt).

Menjalankan seluruh ablation wajib & tambahan Sprint 2 (semua 1 seed = 1, tanpa
menyentuh data uji holdout P07-P08) dan menyimpan hasilnya ke
``results/ablation_sprint2/ringkasan_ablasi.json`` dan ``reports/hasil_ablasi_sprint2.md``.

Penggunaan:
    python -m src.protokol.jalankan_ablasi_sprint2
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common.evaluate import macro_f1, akurasi  # noqa: E402
from src.pembanding import fitur_sendi_rf as rf_mod  # noqa: E402
from src.protokol import data  # noqa: E402


def _muat_modul(jalur: Path, nama: str):
    spec = importlib.util.spec_from_file_location(nama, jalur)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def _eval_metrik(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "val_macro_f1": round(macro_f1(y_true, y_pred), 4),
        "val_acc": round(akurasi(y_true, y_pred), 4),
    }


def _muat_piksel_p0() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    jalur = AKAR / "data" / "fitur_piksel_non_uji_16nov.npz"
    if not jalur.exists():
        return None
    with np.load(jalur, allow_pickle=True) as d:
        X = d["X_piksel"].astype(np.float32)  # [42, 36, 216]
        y = d["y_kelas"].astype(np.int64)
        p = d["partisipan"].astype(str)

    # Buat klip 8 frame (4 detik @ 2fps) langkah 4 frame -> 8 klip/kondisi (identik struktur A1)
    from src.protokol.pemotong_jendela import buat_jendela_geser

    X_klip, idx = buat_jendela_geser(X, panjang_jendela=8, langkah=4)
    y_klip = y[idx]
    p_klip = p[idx]

    m_tr = np.isin(p_klip, list(data.PARTISIPAN_LATIH))
    m_va = np.isin(p_klip, list(data.PARTISIPAN_VAL))
    Xtr, ytr = X_klip[m_tr], y_klip[m_tr]
    Xva, yva = X_klip[m_va], y_klip[m_va]
    mu = Xtr.mean(axis=(0, 1), keepdims=True)
    sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6
    return ((Xtr - mu) / sd).astype(np.float32), ytr, ((Xva - mu) / sd).astype(np.float32), yva


def main() -> None:
    t_mulai = time.time()
    cnn_mod = _muat_modul(AKAR / "models" / "122450129" / "run.py", "mod_cnn")
    rnn_mod = _muat_modul(AKAR / "models" / "123450063" / "run.py", "mod_rnn")
    trf_mod = _muat_modul(AKAR / "models" / "123450070" / "run.py", "mod_trf")
    ae_mod = _muat_modul(AKAR / "models" / "123450073" / "run.py", "mod_ae")

    Xtr1, ytr1, Xva1, yva1, _, _ = data.muat(koreksi=True)
    Xtr0, ytr0, Xva0, yva0, _, _ = data.muat(koreksi=False)

    hasil: dict[str, Any] = {}

    # 1. Ablation WAJIB A0 (sebelum koreksi) vs A1 (sesudah koreksi 28-46s) — semua jalur
    print("=== 1. Ablation A0 vs A1 (semua jalur, seed=1) ===", flush=True)
    a0_a1: list[dict[str, Any]] = []
    # Non-DL RF
    clf_rf0 = rf_mod.latih_rf(Xtr0, ytr0, seed=1)
    m_rf0 = _eval_metrik(yva0, clf_rf0.predict(rf_mod.ringkas_fitur_klip(Xva0)))
    clf_rf1 = rf_mod.latih_rf(Xtr1, ytr1, seed=1)
    m_rf1 = _eval_metrik(yva1, clf_rf1.predict(rf_mod.ringkas_fitur_klip(Xva1)))
    a0_a1.append({"jalur": "Non-DL RF", "a0_f1": m_rf0["val_macro_f1"], "a1_f1": m_rf1["val_macro_f1"], "delta": round(m_rf1["val_macro_f1"] - m_rf0["val_macro_f1"], 4)})

    for nama_j, fn, kw in [
        ("CNN (122450129)", cnn_mod.latih_pada_split, {"norm": "group", "dilation_mode": "multi", "clip_val": 10.0}),
        ("RNN (123450063)", rnn_mod.latih_pada_split, {"bidirectional": True, "pooling": "meanmax", "clip_val": 10.0}),
        ("Transformer (123450070)", trf_mod.latih_pada_split, {"patch": 5, "pakai_pe": True, "clip_val": 10.0}),
        ("Autoencoder (123450073)", ae_mod.latih_pada_split, {"norm": "group", "latent": 12, "recon_weight": 0.15, "clip_val": 10.0}),
    ]:
        _, pv0, _, _, _ = fn(Xtr0, ytr0, Xva0, yva0, seed=1, **kw)
        _, pv1, _, _, _ = fn(Xtr1, ytr1, Xva1, yva1, seed=1, **kw)
        m0 = _eval_metrik(yva0, pv0)
        m1 = _eval_metrik(yva1, pv1)
        a0_a1.append({"jalur": nama_j, "a0_f1": m0["val_macro_f1"], "a1_f1": m1["val_macro_f1"], "delta": round(m1["val_macro_f1"] - m0["val_macro_f1"], 4)})
    hasil["a0_vs_a1"] = a0_a1
    print("A0 vs A1:", a0_a1, flush=True)

    # 2. Ablation P0 (Piksel+gerak) vs P1 (Pose 33 titik)
    print("=== 2. Ablation P0 (Piksel+gerak) vs P1 (Pose 36 fitur) ===", flush=True)
    p0_p1: list[dict[str, Any]] = []
    p0_data = _muat_piksel_p0()
    if p0_data is not None:
        Xtr_p, ytr_p, Xva_p, yva_p = p0_data
        clf_p0 = rf_mod.latih_rf(Xtr_p, ytr_p, seed=1)
        mp0_rf = _eval_metrik(yva_p, clf_p0.predict(rf_mod.ringkas_fitur_klip(Xva_p)))
        p0_p1.append({"jalur": "Non-DL RF", "p0_f1": mp0_rf["val_macro_f1"], "p1_f1": m_rf1["val_macro_f1"], "delta": round(m_rf1["val_macro_f1"] - mp0_rf["val_macro_f1"], 4)})

        _, pv_p0_cnn, _, _, _ = cnn_mod.latih_pada_split(Xtr_p, ytr_p, Xva_p, yva_p, seed=1, norm="group", clip_val=10.0)
        mp0_cnn = _eval_metrik(yva_p, pv_p0_cnn)
        p0_p1.append({"jalur": "CNN (122450129)", "p0_f1": mp0_cnn["val_macro_f1"], "p1_f1": a0_a1[1]["a1_f1"], "delta": round(a0_a1[1]["a1_f1"] - mp0_cnn["val_macro_f1"], 4)})

        _, pv_p0_rnn, _, _, _ = rnn_mod.latih_pada_split(Xtr_p, ytr_p, Xva_p, yva_p, seed=1, clip_val=10.0)
        mp0_rnn = _eval_metrik(yva_p, pv_p0_rnn)
        p0_p1.append({"jalur": "RNN (123450063)", "p0_f1": mp0_rnn["val_macro_f1"], "p1_f1": a0_a1[2]["a1_f1"], "delta": round(a0_a1[2]["a1_f1"] - mp0_rnn["val_macro_f1"], 4)})

        _, pv_p0_trf, _, _, _ = trf_mod.latih_pada_split(Xtr_p, ytr_p, Xva_p, yva_p, seed=1, patch=2, clip_val=10.0)
        mp0_trf = _eval_metrik(yva_p, pv_p0_trf)
        p0_p1.append({"jalur": "Transformer (123450070)", "p0_f1": mp0_trf["val_macro_f1"], "p1_f1": a0_a1[3]["a1_f1"], "delta": round(a0_a1[3]["a1_f1"] - mp0_trf["val_macro_f1"], 4)})
    hasil["p0_vs_p1"] = p0_p1
    print("P0 vs P1:", p0_p1, flush=True)

    # 3. Ablation Khusus CNN (#20)
    print("=== 3. Ablation CNN (#20) ===", flush=True)
    abl_cnn = []
    for label, kw in [
        ("Sprint 1: BatchNorm1d + tanpa clamp", {"norm": "batch", "dilation_mode": "multi", "clip_val": 0.0, "fitur_mode": "semua"}),
        ("GroupNorm(8) tanpa clamp", {"norm": "group", "dilation_mode": "multi", "clip_val": 0.0, "fitur_mode": "semua"}),
        ("Sprint 2 Final: GroupNorm(8) + clamp(±10) + multi-dilation (1,2,4)", {"norm": "group", "dilation_mode": "multi", "clip_val": 10.0, "fitur_mode": "semua"}),
        ("Konvolusi standar dilation (1,1,1) + GroupNorm(8) + clamp(±10)", {"norm": "group", "dilation_mode": "standar", "clip_val": 10.0, "fitur_mode": "semua"}),
        ("Fitur sudut saja (12 fitur) + GroupNorm(8)", {"norm": "group", "dilation_mode": "multi", "clip_val": 10.0, "fitur_mode": "sudut"}),
    ]:
        _, pv, _, info, _ = cnn_mod.latih_pada_split(Xtr1, ytr1, Xva1, yva1, seed=1, **kw)
        abl_cnn.append({"varian": label, **_eval_metrik(yva1, pv), "param": info["parameter"], "latensi_ms": info["latensi_ms"]})
    hasil["cnn_ablation"] = abl_cnn

    # 4. Ablation Khusus RNN (#21)
    print("=== 4. Ablation RNN (#21) ===", flush=True)
    abl_rnn = []
    for label, kw in [
        ("Sprint 2 Final: Bi-GRU + MeanMax + clamp(±10)", {"bidirectional": True, "pooling": "meanmax", "clip_val": 10.0, "fitur_mode": "semua"}),
        ("Sprint 1: Bi-GRU + MeanMax tanpa clamp", {"bidirectional": True, "pooling": "meanmax", "clip_val": 0.0, "fitur_mode": "semua"}),
        ("Unidirectional GRU + MeanMax", {"bidirectional": False, "pooling": "meanmax", "clip_val": 10.0, "fitur_mode": "semua"}),
        ("Bi-GRU + h_last pooling", {"bidirectional": True, "pooling": "last", "clip_val": 10.0, "fitur_mode": "semua"}),
        ("Bi-GRU + sudut pose saja (12 fitur)", {"bidirectional": True, "pooling": "meanmax", "clip_val": 10.0, "fitur_mode": "sudut"}),
    ]:
        _, pv, _, info, _ = rnn_mod.latih_pada_split(Xtr1, ytr1, Xva1, yva1, seed=1, **kw)
        abl_rnn.append({"varian": label, **_eval_metrik(yva1, pv), "param": info["parameter"], "latensi_ms": info["latensi_ms"]})
    hasil["rnn_ablation"] = abl_rnn

    # 5. Ablation Khusus Transformer (#22)
    print("=== 5. Ablation Transformer (#22) ===", flush=True)
    abl_trf = []
    for label, kw in [
        ("Sprint 2 Final: Patch=5 (8 token) + SinPE + clamp(±10)", {"patch": 5, "pakai_pe": True, "clip_val": 10.0, "fitur_mode": "semua"}),
        ("Patch=1 (40 token per-frame) + SinPE", {"patch": 1, "pakai_pe": True, "clip_val": 10.0, "fitur_mode": "semua"}),
        ("Patch=10 (4 token) + SinPE", {"patch": 10, "pakai_pe": True, "clip_val": 10.0, "fitur_mode": "semua"}),
        ("Patch=5 tanpa Positional Encoding (NoPE)", {"patch": 5, "pakai_pe": False, "clip_val": 10.0, "fitur_mode": "semua"}),
        ("Patch=5 + token sudut pose saja (12 fitur)", {"patch": 5, "pakai_pe": True, "clip_val": 10.0, "fitur_mode": "sudut"}),
    ]:
        _, pv, _, info, _ = trf_mod.latih_pada_split(Xtr1, ytr1, Xva1, yva1, seed=1, **kw)
        abl_trf.append({"varian": label, **_eval_metrik(yva1, pv), "param": info["parameter"], "latensi_ms": info["latensi_ms"]})
    hasil["trf_ablation"] = abl_trf

    # 6. Ablation Khusus AE (#23)
    print("=== 6. Ablation AE (#23) ===", flush=True)
    abl_ae = []
    for label, kw in [
        ("Sprint 1: BatchNorm1d + latent=12 + w=0,30 tanpa clamp", {"norm": "batch", "latent": 12, "recon_weight": 0.30, "clip_val": 0.0}),
        ("Sprint 2 Final: GroupNorm(4) + latent=12 + w=0,15 + clamp(±10)", {"norm": "group", "latent": 12, "recon_weight": 0.15, "clip_val": 10.0}),
        ("GroupNorm(4) + w=0,00 (tanpa rekonstruksi)", {"norm": "group", "latent": 12, "recon_weight": 0.0, "clip_val": 10.0}),
        ("GroupNorm(4) + w=0,30 (rekonstruksi lebih kuat)", {"norm": "group", "latent": 12, "recon_weight": 0.30, "clip_val": 10.0}),
        ("GroupNorm(4) + bottleneck latent=8", {"norm": "group", "latent": 8, "recon_weight": 0.15, "clip_val": 10.0}),
        ("GroupNorm(4) + bottleneck latent=24", {"norm": "group", "latent": 24, "recon_weight": 0.15, "clip_val": 10.0}),
    ]:
        _, pv, _, info, _ = ae_mod.latih_pada_split(Xtr1, ytr1, Xva1, yva1, seed=1, **kw)
        abl_ae.append({
            "varian": label,
            **_eval_metrik(yva1, pv),
            "val_recon_mse": round(info["val_recon_mse"], 4),
            "param": info["parameter"],
            "latensi_ms": info["latensi_ms"],
        })
    hasil["ae_ablation"] = abl_ae

    # 7. Ablation Non-DL (#24)
    print("=== 7. Ablation Non-DL (#24) ===", flush=True)
    abl_nondl = []
    for label, sub_f, cw, tipe in [
        ("RF 200 pohon — 36 fitur pose lengkap (180 stat), cw=None (baku)", "semua", None, "rf"),
        ("RF 200 pohon — 36 fitur pose lengkap, cw=balanced", "semua", "balanced", "rf"),
        ("RF 200 pohon — 12 sudut pose saja (60 stat)", "sudut", None, "rf"),
        ("RF 200 pohon — 24 koordinat relatif saja (120 stat)", "koordinat", None, "rf"),
        ("RBF-SVM ringan — 36 fitur pose lengkap (180 stat)", "semua", None, "svm"),
        ("RBF-SVM ringan — 12 sudut pose saja (60 stat)", "sudut", None, "svm"),
    ]:
        Xtr_s, _ = rf_mod.pilih_subset_fitur(Xtr1, sub_f)
        Xva_s, _ = rf_mod.pilih_subset_fitur(Xva1, sub_f)
        if tipe == "svm":
            clf = rf_mod.latih_svm(Xtr_s, ytr1, seed=1, class_weight=cw)
            pv = clf.predict(np.clip(rf_mod.ringkas_fitur_klip(Xva_s), -15.0, 15.0))
            lat = rf_mod.ukur_latensi_ms(clf, Xva_s, clip_svm=True)
            komp = int(clf.named_steps["svm"].support_vectors_.shape[0])
        else:
            clf = rf_mod.latih_rf(Xtr_s, ytr1, seed=1, class_weight=cw)
            pv = clf.predict(rf_mod.ringkas_fitur_klip(Xva_s))
            lat = rf_mod.ukur_latensi_ms(clf, Xva_s, clip_svm=False)
            komp = int(sum(e.tree_.node_count for e in clf.estimators_))
        abl_nondl.append({"varian": label, **_eval_metrik(yva1, pv), "kompleksitas": komp, "latensi_ms": round(lat, 2)})
    hasil["non_dl_ablation"] = abl_nondl

    # 8. Validasi Silang Leave-One-Participant-Out (LOPO-CV pada 6 partisipan non-uji P01-P06)
    print("=== 8. LOPO-CV 6 Partisipan Non-Uji (P01-P06, tanpa P07-P08) ===", flush=True)
    lopo_res: dict[str, dict[str, Any]] = {}
    jalur_lopo = [
        ("non_dl_rf", "Non-DL RF"),
        ("non_dl_svm", "Non-DL RBF-SVM"),
        ("122450129", "CNN (122450129)"),
        ("123450063", "RNN (123450063)"),
        ("123450070", "Transformer (123450070)"),
        ("123450073", "Autoencoder (123450073)"),
    ]
    for kode, nama_j in jalur_lopo:
        per_p: dict[str, float] = {}
        for p_id in data.PARTISIPAN_NON_UJI:
            Xtr_l, ytr_l, Xva_l, yva_l = data.muat_lopo_non_uji(p_id)
            if kode == "non_dl_rf":
                clf = rf_mod.latih_rf(Xtr_l, ytr_l, seed=1)
                pv = clf.predict(rf_mod.ringkas_fitur_klip(Xva_l))
            elif kode == "non_dl_svm":
                clf = rf_mod.latih_svm(Xtr_l, ytr_l, seed=1)
                pv = clf.predict(np.clip(rf_mod.ringkas_fitur_klip(Xva_l), -15.0, 15.0))
            elif kode == "122450129":
                _, pv, _, _, _ = cnn_mod.latih_pada_split(Xtr_l, ytr_l, Xva_l, yva_l, seed=1, norm="group", clip_val=10.0)
            elif kode == "123450063":
                _, pv, _, _, _ = rnn_mod.latih_pada_split(Xtr_l, ytr_l, Xva_l, yva_l, seed=1, clip_val=10.0)
            elif kode == "123450070":
                _, pv, _, _, _ = trf_mod.latih_pada_split(Xtr_l, ytr_l, Xva_l, yva_l, seed=1, patch=5, clip_val=10.0)
            else:
                _, pv, _, _, _ = ae_mod.latih_pada_split(Xtr_l, ytr_l, Xva_l, yva_l, seed=1, norm="group", latent=12, recon_weight=0.15, clip_val=10.0)
            per_p[p_id] = round(macro_f1(yva_l, pv), 4)
        vals = np.array(list(per_p.values()), dtype=float)
        lopo_res[kode] = {
            "nama": nama_j,
            "per_partisipan": per_p,
            "mean_f1": round(float(vals.mean()), 4),
            "std_f1": round(float(vals.std(ddof=0)), 4),
        }
        print(f"LOPO {nama_j}: {lopo_res[kode]['mean_f1']:.4f} ± {lopo_res[kode]['std_f1']:.4f} | {per_p}", flush=True)
    hasil["lopo_non_uji"] = lopo_res
    hasil["durasi_total_detik"] = round(time.time() - t_mulai, 1)

    out_dir = AKAR / "results" / "ablation_sprint2"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ringkasan_ablasi.json").write_text(
        json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Render Markdown lengkap
    md = [
        "# Rekap Eksperimen Ablation & LOPO-CV Sprint 2 — Tim 7",
        "",
        f"Dijalankan oleh `python -m src.protokol.jalankan_ablasi_sprint2` (seed=1, holdout `P07–P08` tidak disentuh, durasi total `{hasil['durasi_total_detik']} s`).",
        "",
        "## 1. Ablation Wajib: Sebelum (`A0`) vs Sesudah Koreksi (`A1: 28–46 s`)",
        "",
        "| Jalur | Val Macro-F1 `A0` (Tanpa Koreksi) | Val Macro-F1 `A1` (Koreksi 28–46 s) | Kenaikan (`ΔF1`) |",
        "|---|---:|---:|---:|",
    ]
    for r in a0_a1:
        md.append(f"| {r['jalur']} | {r['a0_f1']:.4f} | **{r['a1_f1']:.4f}** | +{r['delta']:.4f} |")

    if p0_p1:
        md += [
            "",
            "## 2. Ablation Utama: Piksel+Gerak (`P0`) vs Titik Pose 33 Titik (`P1`)",
            "",
            "| Jalur | Val Macro-F1 `P0` (Piksel 12×9 + Gerak) | Val Macro-F1 `P1` (Pose 36 Fitur) | Kenaikan (`ΔF1`) |",
            "|---|---:|---:|---:|",
        ]
        for r in p0_p1:
            tanda = "+" if r["delta"] >= 0 else ""
            md.append(f"| {r['jalur']} | {r['p0_f1']:.4f} | **{r['p1_f1']:.4f}** | {tanda}{r['delta']:.4f} |")

    for judul, kunci_tbl, ekstra in [
        ("## 3. Ablation Jalur CNN (`122450129` — #20)", "cnn_ablation", "param"),
        ("## 4. Ablation Jalur RNN (`123450063` — #21)", "rnn_ablation", "param"),
        ("## 5. Ablation Jalur Transformer (`123450070` — #22)", "trf_ablation", "param"),
        ("## 6. Ablation Jalur Autoencoder (`123450073` — #23)", "ae_ablation", "ae"),
        ("## 7. Ablation Pembanding Non-DL (`#24`)", "non_dl_ablation", "nondl"),
    ]:
        md += ["", judul, ""]
        if ekstra == "ae":
            md += [
                "| Varian | Val Macro-F1 | Val Acc | Val Recon MSE | Parameter | Latensi (ms) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for r in hasil[kunci_tbl]:
                md.append(f"| {r['varian']} | {r['val_macro_f1']:.4f} | {r['val_acc']:.4f} | {r['val_recon_mse']:.4f} | {r['param']:,} | {r['latensi_ms']:.2f} |".replace(",", "."))
        elif ekstra == "nondl":
            md += [
                "| Varian | Val Macro-F1 | Val Acc | Simpul / SV | Latensi (ms) |",
                "|---|---:|---:|---:|---:|",
            ]
            for r in hasil[kunci_tbl]:
                md.append(f"| {r['varian']} | {r['val_macro_f1']:.4f} | {r['val_acc']:.4f} | {r['kompleksitas']:,} | {r['latensi_ms']:.2f} |".replace(",", "."))
        else:
            md += [
                "| Varian | Val Macro-F1 | Val Acc | Parameter | Latensi (ms) |",
                "|---|---:|---:|---:|---:|",
            ]
            for r in hasil[kunci_tbl]:
                md.append(f"| {r['varian']} | {r['val_macro_f1']:.4f} | {r['val_acc']:.4f} | {r['param']:,} | {r['latensi_ms']:.2f} |".replace(",", "."))

    md += [
        "",
        "## 8. Validasi Silang Leave-One-Participant-Out (LOPO-CV 6 Non-Uji: `P01–P06`)",
        "",
        "| Jalur | `P01` | `P02` | `P03` | `P04` | `P05` | `P06` | **LOPO Mean ± Std** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kode, info in lopo_res.items():
        pp = info["per_partisipan"]
        md.append(
            f"| {info['nama']} | {pp['P01']:.4f} | {pp['P02']:.4f} | {pp['P03']:.4f} | "
            f"{pp['P04']:.4f} | {pp['P05']:.4f} | {pp['P06']:.4f} | **{info['mean_f1']:.4f} ± {info['std_f1']:.4f}** |"
        )
    md.append("")

    out_md = AKAR / "reports" / "hasil_ablasi_sprint2.md"
    out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"Rekap ablation & LOPO-CV selesai ({hasil['durasi_total_detik']}s) -> {out_md.relative_to(AKAR)}", flush=True)


if __name__ == "__main__":
    main()
