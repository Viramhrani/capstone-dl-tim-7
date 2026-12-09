"""Bangkitkan grafik ringkasan Sprint 2 tanpa wajah partisipan untuk laporan & sampul Portofolio."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AKAR = Path(__file__).resolve().parents[3]


def main() -> None:
    abl = json.loads((AKAR / "results/ablation_sprint2/ringkasan_ablasi.json").read_text("utf-8"))
    rep = json.loads((AKAR / "results/hitung_repetisi/metrics_repetisi.json").read_text("utf-8"))
    seeds = {
        k: json.loads((AKAR / f"results/{k}/seeds_summary.json").read_text("utf-8"))
        for k in ["baseline", "pembanding_rf", "122450129", "123450063", "123450070", "123450073"]
    }

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    fig.suptitle(
        "Tim 7 (Ruang Gerak) — Ringkasan Evaluasi Sprint 2 (Pose 33 Titik MediaPipe, Tanpa Wajah)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel A: 3-seed vs LOPO-CV
    ax = axes[0, 0]
    labels = ["Baseline\nMLP", "Non-DL\nRF", "CNN\n(Vira)", "RNN\n(Arya)", "Transformer\n(Salsabila)", "AE\n(Monica)"]
    keys = ["baseline", "pembanding_rf", "122450129", "123450063", "123450070", "123450073"]
    lopo_keys = [None, "non_dl_rf", "122450129", "123450063", "123450070", "123450073"]
    s_mean = [seeds[k]["val_macro_f1_mean"] for k in keys]
    s_std = [seeds[k]["val_macro_f1_std"] for k in keys]
    l_mean = [0 if lk is None else abl["lopo_non_uji"][lk]["mean_f1"] for lk in lopo_keys]
    l_std = [0 if lk is None else abl["lopo_non_uji"][lk]["std_f1"] for lk in lopo_keys]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, s_mean, w, yerr=s_std, capsize=3, label="3-Seed Val (P05-P06)", color="#2563eb")
    ax.bar(x[1:] + w / 2, l_mean[1:], w, yerr=l_std[1:], capsize=3, label="LOPO-CV (6 Non-Uji)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.75, 1.04)
    ax.set_ylabel("Macro-F1")
    ax.set_title("A. Komparasi 3-Seed & LOPO-CV (Holdout P07-P08 Tersegel)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel B: A0 vs A1
    ax = axes[0, 1]
    a0a1 = abl["a0_vs_a1"]
    jl = [r["jalur"].split(" ")[0] for r in a0a1]
    xb = np.arange(len(jl))
    ax.bar(xb - w / 2, [r["a0_f1"] for r in a0a1], w, label="A0 (Sebelum koreksi)", color="#ef4444")
    ax.bar(xb + w / 2, [r["a1_f1"] for r in a0a1], w, label="A1 (Koreksi 28-46s)", color="#16a34a")
    ax.axhline(0.25, ls="--", color="#64748b", lw=1, label="Acak 4 kelas (0,25)")
    ax.set_xticks(xb)
    ax.set_xticklabels(jl, fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Val Macro-F1")
    ax.set_title("B. Ablation Wajib: Sebelum (A0) vs Sesudah Koreksi (A1)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel C: P0 vs P1
    ax = axes[1, 0]
    p0p1 = abl["p0_vs_p1"]
    jp = [r["jalur"].split(" ")[0] for r in p0p1]
    xc = np.arange(len(jp))
    ax.bar(xc - w / 2, [r["p0_f1"] for r in p0p1], w, label="P0 (Piksel 12x9 + Gerak)", color="#f59e0b")
    ax.bar(xc + w / 2, [r["p1_f1"] for r in p0p1], w, label="P1 (Pose 33 Titik MediaPipe)", color="#0ea5e9")
    ax.set_xticks(xc)
    ax.set_xticklabels(jp, fontsize=9)
    ax.set_ylim(0.5, 1.06)
    ax.set_ylabel("Val Macro-F1")
    ax.set_title("C. Ablation Utama: Piksel (P0) vs Titik Pose (P1)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # Panel D: Hitung Repetisi MAE
    ax = axes[1, 1]
    r_labels = ["Asumsi Naif\n(10 kali)", "R0\n(1 Sendi Tetap)", "R1\n(Adaptif per Kelas)"]
    r_vals = [rep["mae_asumsi_naif_10"], rep["mae_r0"], rep["mae_r1"]]
    colors = ["#dc2626", "#f97316", "#059669"]
    bars = ax.bar(r_labels, r_vals, color=colors, width=0.52)
    for b, v in zip(bars, r_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.3f}", ha="center", fontweight="bold", fontsize=10)
    ax.set_ylim(0, max(r_vals) + 1.1)
    ax.set_ylabel("MAE Repetisi (14 Kondisi Val)")
    ax.set_title("D. Ablation Hitung Repetisi (R0 vs R1 pada Pose 18 Detik)")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = AKAR / "reports/grafik_sprint2_ringkasan.png"
    out_png.parent.mkdir(exist_ok=True)
    plt.savefig(out_png, dpi=150)

    src_sheet = Path(r"C:\Users\asus\.gemini\antigravity\brain\3efdec8d-2959-4a01-8cd8-78b4b8b30775\scratch\val_waveforms_p05_p06.png")
    dst_sheet = AKAR / "sprint/sprint-2/03_MONICA_AE/25_KOREKSI_PROTOKOL_DAN_ACUAN_HITUNGAN/hasil_pekerjaan/lembar_verifikasi_pose_14_kondisi.png"
    if src_sheet.exists():
        dst_sheet.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_sheet, dst_sheet)
    print(f"Grafik tersimpan -> {out_png.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
