"""Analisis kesalahan & diagnostik kelas sulit Sprint 2 — Tim 7.

Penggunaan:
    python -m src.protokol.analisis

Menjalankan ``src.protokol.analisis_kesalahan`` lalu menambahkan diagnostik pasangan kelas
sulit yang disarankan pembimbing pada Sprint 2:
1. Pasangan ``peregangan pergelangan`` vs ``angkat kedua lengan`` (Ablation diagnostik #5).
2. Pasangan ``putar leher pelan`` vs ``putar bahu`` (audit Kondisi #47 P05).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.protokol import analisis_kesalahan  # noqa: E402


def _ringkas_pasangan(cm: list[list[int]], i: int, j: int) -> dict[str, int | float]:
    mat = np.asarray(cm, dtype=np.int64)
    benar_ij = int(mat[i, i] + mat[j, j])
    tertukar_ij = int(mat[i, j] + mat[j, i])
    total_ij = int(mat[i, :].sum() + mat[j, :].sum())
    # F1 terbatas pada pasangan (i, j)
    f1s = []
    for c in (i, j):
        tp = int(mat[c, c])
        fp = int(mat[:, c].sum() - tp)
        fn = int(mat[c, :].sum() - tp)
        f1s.append(0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn))
    return {
        "benar_pasangan": benar_ij,
        "tertukar_antar_pasangan": tertukar_ij,
        "total_klip_pasangan": total_ij,
        "f1_rata_pasangan": round(float(np.mean(f1s)), 4),
    }


def main() -> None:
    laporan = analisis_kesalahan.kumpulkan_analisis()
    nama_kelas = laporan["nama_kelas"]
    i_lengan = nama_kelas.index("angkat kedua lengan")
    i_pergelangan = nama_kelas.index("peregangan pergelangan")
    i_bahu = nama_kelas.index("putar bahu")
    i_leher = nama_kelas.index("putar leher pelan")

    diagnostik: dict[str, dict[str, dict[str, int | float]]] = {}
    for nama, info in laporan["model"].items():
        cm = info["confusion_matrix"]
        diagnostik[nama] = {
            "pergelangan_vs_angkat_lengan": _ringkas_pasangan(cm, i_pergelangan, i_lengan),
            "leher_vs_putar_bahu": _ringkas_pasangan(cm, i_leher, i_bahu),
        }
    laporan["diagnostik_pasangan"] = diagnostik

    md_dasar = analisis_kesalahan.render_markdown(laporan).rstrip()
    tambahan = [
        "",
        "## 4. Diagnostik Pasangan Kelas Sulit (Sprint 2)",
        "",
        "| Model / NIM | Pasangan `pergelangan` ↔ `angkat lengan` (Tertukar / F1 Rata) | Pasangan `putar leher` ↔ `putar bahu` (Tertukar / F1 Rata) |",
        "|---|---:|---:|",
    ]
    for nama, d in diagnostik.items():
        p1 = d["pergelangan_vs_angkat_lengan"]
        p2 = d["leher_vs_putar_bahu"]
        tambahan.append(
            f"| `{nama}` | {p1['tertukar_antar_pasangan']} klip / `{p1['f1_rata_pasangan']:.4f}` | "
            f"{p2['tertukar_antar_pasangan']} klip / `{p2['f1_rata_pasangan']:.4f}` |"
        )
    tambahan.append("")

    out_dir = AKAR / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "analisis_kesalahan.json").write_text(
        json.dumps(laporan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_path = out_dir / "analisis_kesalahan.md"
    md_path.write_text(md_dasar + "\n" + "\n".join(tambahan), encoding="utf-8")
    print(f"Analisis kesalahan + diagnostik pasangan ditulis -> {md_path.relative_to(AKAR)} ({len(laporan['model'])} model)")


if __name__ == "__main__":
    main()
