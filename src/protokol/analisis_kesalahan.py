"""Analisis kesalahan menyeluruh pada split validasi (P05-P06) untuk Tim 7.

Penggunaan:
    python -m src.protokol.analisis_kesalahan

Membaca ``results/*/metrics.json`` dan ``results/*/pred_val.npy`` yang memiliki
``data_hash`` sama dengan protokol aktif, lalu menghitung:
1. Metrik tingkat klip (val_acc, val_macro_f1) dan kesamaan data_hash.
2. Precision, Recall, dan F1 per kelas latihan (4 kelas).
3. Confusion matrix 4x4 per model.
4. Akurasi per partisipan validasi (P05 vs P06) untuk mendeteksi kesenjangan generalisasi.
5. Akurasi tingkat kondisi (voting mayoritas 8 klip per kondisi pada 14 kondisi validasi)
   serta daftar kondisi mana saja yang salah diprediksi.

Catatan protokol:
    Skrip ini HANYA menyentuh split validasi (P05-P06). Data uji holdout (P07-P08)
    tidak pernah dimuat ke perhitungan evaluasi kesalahan di Sprint 1.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

URUTAN_MODEL = (
    "baseline",
    "pembanding_rf",
    "122450129",
    "123450063",
    "123450070",
    "123450073",
)

LABEL_SINGKAT = {
    "angkat kedua lengan": "angkat_lengan",
    "peregangan pergelangan": "pergelangan",
    "putar bahu": "putar_bahu",
    "putar leher pelan": "putar_leher",
}


def hitung_per_kelas(y_true: np.ndarray, y_pred: np.ndarray, nama_kelas: tuple[str, ...]) -> list[dict[str, Any]]:
    baris = []
    for c, nama in enumerate(nama_kelas):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        dukungan = int((y_true == c).sum())
        prec = 0.0 if (tp + fp) == 0 else tp / (tp + fp)
        rec = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
        f1 = 0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn)
        baris.append(
            {
                "kelas": c,
                "nama": nama,
                "dukungan": dukungan,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            }
        )
    return baris


def hitung_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> list[list[int]]:
    cm = np.zeros((k, k), dtype=np.int64)
    for yt, yp in zip(y_true.tolist(), y_pred.tolist()):
        cm[int(yt), int(yp)] += 1
    return cm.tolist()


def evaluasi_per_kondisi(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    no_kondisi: np.ndarray,
    partisipan: np.ndarray,
    nama_kelas: tuple[str, ...],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Agregasi voting mayoritas 8 klip/kondisi pada 14 kondisi validasi."""
    kondisi_unik = sorted(set(int(x) for x in no_kondisi.tolist()))
    benar = 0
    salah_list: list[dict[str, Any]] = []
    for no in kondisi_unik:
        m = no_kondisi == no
        yt = int(y_true[m][0])
        part = str(partisipan[m][0])
        suara = np.bincount(y_pred[m], minlength=len(nama_kelas))
        yp = int(suara.argmax())
        n_klip = int(m.sum())
        n_benar_klip = int((y_pred[m] == yt).sum())
        if yp == yt:
            benar += 1
        else:
            salah_list.append(
                {
                    "no_kondisi": no,
                    "partisipan": part,
                    "kelas_asli": nama_kelas[yt],
                    "kelas_prediksi": nama_kelas[yp],
                    "klip_benar": f"{n_benar_klip}/{n_klip}",
                    "suara_prediksi": f"{int(suara[yp])}/{n_klip}",
                }
            )
    ringkas = {
        "kondisi_benar": benar,
        "kondisi_total": len(kondisi_unik),
        "akurasi_kondisi": round(benar / len(kondisi_unik), 6) if kondisi_unik else 0.0,
    }
    return ringkas, salah_list


def kumpulkan_analisis() -> dict[str, Any]:
    _, _, _, y_val, _, _, meta = data.muat_dengan_meta()
    nama_kelas = tuple(meta["nama_kelas"])
    part_val = np.asarray(meta["partisipan_val"], dtype=str)
    no_val = np.asarray(meta["no_kondisi_val"], dtype=np.int64)
    hash_aktif = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())

    hasil_dir = AKAR / "results"
    kandidat = list(URUTAN_MODEL)
    if hasil_dir.exists():
        for p in sorted(hasil_dir.iterdir()):
            if p.is_dir() and p.name not in kandidat and (p / "metrics.json").exists():
                kandidat.append(p.name)

    daftar_model: dict[str, Any] = {}
    for nama in kandidat:
        m_path = hasil_dir / nama / "metrics.json"
        p_path = hasil_dir / nama / "pred_val.npy"
        if not (m_path.exists() and p_path.exists()):
            continue
        met = json.loads(m_path.read_text("utf-8"))
        if met.get("data_hash") != hash_aktif:
            continue
        pred = np.load(p_path)
        if pred.ndim == 2:
            pred = pred.argmax(axis=1)
        pred = pred.astype(np.int64).ravel()
        if len(pred) != len(y_val):
            continue

        per_kelas = hitung_per_kelas(y_val, pred, nama_kelas)
        cm = hitung_confusion_matrix(y_val, pred, len(nama_kelas))
        per_part: dict[str, dict[str, Any]] = {}
        for p_id in sorted(set(part_val.tolist())):
            mp = part_val == p_id
            per_part[p_id] = {
                "n_klip": int(mp.sum()),
                "benar": int((pred[mp] == y_val[mp]).sum()),
                "acc": round(float((pred[mp] == y_val[mp]).mean()), 6),
            }
        ringkas_kond, salah_kond = evaluasi_per_kondisi(y_val, pred, no_val, part_val, nama_kelas)

        daftar_model[nama] = {
            "jalur": met.get("model", ""),
            "seed": met.get("seed", 0),
            "val_acc": met["metrik"].get("val_acc", 0.0),
            "val_macro_f1": met["metrik"].get("val_macro_f1", 0.0),
            "per_kelas": per_kelas,
            "confusion_matrix": cm,
            "per_partisipan": per_part,
            "ringkas_kondisi": ringkas_kond,
            "kondisi_salah": salah_kond,
        }

    return {
        "data_hash": hash_aktif,
        "tugas": data.TUGAS,
        "n_val_klip": int(len(y_val)),
        "n_val_kondisi": int(len(set(no_val.tolist()))),
        "partisipan_val": sorted(set(part_val.tolist())),
        "nama_kelas": list(nama_kelas),
        "model": daftar_model,
    }


def render_markdown(laporan: dict[str, Any]) -> str:
    nama_kelas = laporan["nama_kelas"]
    singkat = [LABEL_SINGKAT.get(k, k) for k in nama_kelas]
    baris = [
        "# Analisis Kesalahan Validasi (P05-P06) — Tim 7",
        "",
        f"- **Tugas:** `{laporan['tugas']}` (4 kelas latihan peregangan meja kerja)",
        f"- **`data_hash` protokol aktif:** `{laporan['data_hash']}`",
        f"- **Cakupan evaluasi:** {laporan['n_val_klip']} klip validasi ({laporan['n_val_kondisi']} kondisi) dari partisipan `{', '.join(laporan['partisipan_val'])}`.",
        "- **Kepatuhan anti-kebocoran:** Data uji holdout `P07-P08` tidak digunakan pada analisis ini (`n_test = 0`).",
        "",
        "## 1. Ringkasan Kinerja Tingkat Klip, Partisipan, dan Kondisi",
        "",
        "| Model / NIM | Jalur | Val Macro-F1 | Val Acc (112 klip) | Acc P05 (56 klip) | Acc P06 (56 klip) | Voting Kondisi (14) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for nama, info in laporan["model"].items():
        p05 = info["per_partisipan"].get("P05", {}).get("acc", 0.0)
        p06 = info["per_partisipan"].get("P06", {}).get("acc", 0.0)
        rk = info["ringkas_kondisi"]
        baris.append(
            f"| `{nama}` | `{info['jalur']}` | {info['val_macro_f1']:.4f} | {info['val_acc']:.4f} | "
            f"{p05:.4f} | {p06:.4f} | {rk['kondisi_benar']}/{rk['kondisi_total']} ({rk['akurasi_kondisi']:.4f}) |"
        )

    baris += [
        "",
        "## 2. F1 Per Kelas Latihan (Validasi P05-P06)",
        "",
        "| Model / NIM | " + " | ".join(nama_kelas) + " |",
        "|---|" + "|".join(["---:"] * len(nama_kelas)) + "|",
    ]
    for nama, info in laporan["model"].items():
        f1s = [f"{r['f1']:.4f}" for r in info["per_kelas"]]
        baris.append(f"| `{nama}` | " + " | ".join(f1s) + " |")

    baris += ["", "## 3. Confusion Matrix dan Kondisi Validasi yang Meleset", ""]
    for nama, info in laporan["model"].items():
        baris.append(f"### `{nama}` (`{info['jalur']}`)")
        baris.append("")
        baris.append("| Asli \\ Prediksi | " + " | ".join(singkat) + " |")
        baris.append("|---|" + "|".join(["---:"] * len(singkat)) + "|")
        for i, row in enumerate(info["confusion_matrix"]):
            baris.append(f"| {singkat[i]} | " + " | ".join(str(v) for v in row) + " |")
        baris.append("")
        if not info["kondisi_salah"]:
            baris.append("- Voting kondisi (14/14): **tidak ada kondisi validasi yang salah diprediksi.**")
        else:
            baris.append("- Kondisi validasi yang meleset pada voting mayoritas 8 klip:")
            for s in info["kondisi_salah"]:
                baris.append(
                    f"  - Kondisi `#{s['no_kondisi']}` (`{s['partisipan']}`): asli `{s['kelas_asli']}` "
                    f"→ diprediksi `{s['kelas_prediksi']}` (klip benar `{s['klip_benar']}`, suara prediksi `{s['suara_prediksi']}`)."
                )
        baris.append("")

    return "\n".join(baris).strip() + "\n"


def main() -> None:
    laporan = kumpulkan_analisis()
    out_dir = AKAR / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "analisis_kesalahan.json"
    md_path = out_dir / "analisis_kesalahan.md"
    json_path.write_text(json.dumps(laporan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(laporan), encoding="utf-8")
    print(f"Analisis kesalahan ditulis -> {md_path.relative_to(AKAR)} ({len(laporan['model'])} model)")


if __name__ == "__main__":
    main()
