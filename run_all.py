"""Satu perintah reproduksi tim — Tim 7 (Ruang Cerdas 5 Volt).

    python run_all.py [--seeds 1] [--final] [--hanya <nim> ...] [--rakit-saja]

Menjalankan secara berurutan pada protokol data primer 16 Nov 2026:
1. Baseline dosen (`src.common.baseline`)
2. Pembanding non-DL biomekanik (`src.pembanding.fitur_sendi_rf`)
3. Keempat model deep learning anggota (`models/<nim>/run.py`) untuk setiap seed
4. Analisis kesalahan pada split validasi P05-P06 (`src.protokol.analisis_kesalahan`)
5. Perakitan tabel perbandingan `reports/hasil_komparasi.md` dari `results/*/metrics.json`
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

AKAR = Path(__file__).resolve().parent
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"

if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

NAMA_ANGGOTA = {
    "baseline": "Baseline Starter (MLP)",
    "pembanding_rf": "Pembanding Non-DL (RF)",
    "122450129": "122450129 (Vira — CNN)",
    "123450063": "123450063 (Arya — RNN)",
    "123450070": "123450070 (Salsabila — TRF)",
    "123450073": "123450073 (Monica — AE)",
}


def jalankan(perintah: list[str]) -> None:
    print("$", " ".join(perintah), flush=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)


def _baca_json(jalur: Path) -> dict[str, Any] | None:
    if not jalur.exists():
        return None
    return json.loads(jalur.read_text("utf-8"))


def _format_int(nilai: Any) -> str:
    if isinstance(nilai, (int, float)) and nilai > 0:
        return f"{int(nilai):,}".replace(",", ".")
    return "-"


def _format_float(nilai: Any, digit: int = 2) -> str:
    if isinstance(nilai, (int, float)):
        return f"{float(nilai):.{digit}f}"
    return "-"


def rakit_laporan(
    riwayat_seed: dict[str, list[dict[str, Any]]],
    urutan_kunci: list[str],
) -> Path:
    hash_aktif = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    tugas = getattr(data, "TUGAS", "klasifikasi")
    analisis = _baca_json(AKAR / "reports" / "analisis_kesalahan.json") or {}
    model_analisis = analisis.get("model", {})

    baris_utama: list[str] = []
    if tugas == "klasifikasi":
        baris_utama += [
            "| Model / Anggota | Jalur | Seed | Val Macro-F1 | Val Acc | Voting Kondisi (14) | Parameter | Latensi (ms) | Durasi (s) | Perangkat |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    else:
        baris_utama += [
            "| Model / Anggota | Jalur | Seed | Val MAE | Val RMSE | Val R2 | Parameter | Latensi (ms) | Durasi (s) | Perangkat |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ]

    semua_hash: set[str] = set()
    ada_test = False
    for kunci in urutan_kunci:
        met = _baca_json(AKAR / "results" / kunci / "metrics.json")
        if met is None:
            continue
        semua_hash.add(str(met.get("data_hash", "")))
        if int(met.get("n_test", 0)) > 0:
            ada_test = True
        log = _baca_json(AKAR / "results" / kunci / "training_log.json") or {}
        mt = met.get("metrik", {})
        label = NAMA_ANGGOTA.get(kunci, kunci)
        jalur = met.get("model", "")
        seed = met.get("seed", "-")
        param_str = _format_int(log.get("parameter"))
        lat_str = _format_float(log.get("latensi_ms"), 2)
        dur_str = _format_float(met.get("durasi_detik", 0.0), 1)
        perangkat = met.get("perangkat", "")

        if tugas == "klasifikasi":
            f1 = float(mt.get("val_macro_f1", float("nan")))
            acc = float(mt.get("val_acc", float("nan")))
            rk = model_analisis.get(kunci, {}).get("ringkas_kondisi")
            if rk:
                kond_str = f"{rk['kondisi_benar']}/{rk['kondisi_total']} ({rk['akurasi_kondisi']:.4f})"
            else:
                kond_str = "-"
            baris_utama.append(
                f"| {label} | `{jalur}` | {seed} | {f1:.4f} | {acc:.4f} | {kond_str} | "
                f"{param_str} | {lat_str} | {dur_str} | {perangkat} |"
            )
        else:
            mae = float(mt.get("val_mae", float("nan")))
            rmse = float(mt.get("val_rmse", float("nan")))
            r2 = float(mt.get("val_r2", float("nan")))
            baris_utama.append(
                f"| {label} | `{jalur}` | {seed} | {mae:.4f} | {rmse:.4f} | {r2:.4f} | "
                f"{param_str} | {lat_str} | {dur_str} | {perangkat} |"
            )

    bagian_multi_seed: list[str] = []
    if any(len(v) > 1 for v in riwayat_seed.values()):
        bagian_multi_seed += [
            "",
            "## Ringkasan Multi-Seed (Rerata ± Simpangan Baku)",
            "",
        ]
        if tugas == "klasifikasi":
            bagian_multi_seed += [
                "| NIM / Anggota | Jalur | Jumlah Seed | Val Macro-F1 (mean ± std) | Val Acc (mean ± std) |",
                "|---|---|---:|---:|---:|",
            ]
            for kunci, daftar in riwayat_seed.items():
                if not daftar:
                    continue
                f1s = np.array([d["metrik"]["val_macro_f1"] for d in daftar], dtype=float)
                accs = np.array([d["metrik"]["val_acc"] for d in daftar], dtype=float)
                bagian_multi_seed.append(
                    f"| {NAMA_ANGGOTA.get(kunci, kunci)} | `{daftar[-1].get('model', '')}` | {len(daftar)} | "
                    f"{f1s.mean():.4f} ± {f1s.std():.4f} | {accs.mean():.4f} ± {accs.std():.4f} |"
                )
        else:
            bagian_multi_seed += [
                "| NIM / Anggota | Jalur | Jumlah Seed | Val MAE (mean ± std) | Val RMSE (mean ± std) |",
                "|---|---|---:|---:|---:|",
            ]
            for kunci, daftar in riwayat_seed.items():
                if not daftar:
                    continue
                maes = np.array([d["metrik"]["val_mae"] for d in daftar], dtype=float)
                rmses = np.array([d["metrik"]["val_rmse"] for d in daftar], dtype=float)
                bagian_multi_seed.append(
                    f"| {NAMA_ANGGOTA.get(kunci, kunci)} | `{daftar[-1].get('model', '')}` | {len(daftar)} | "
                    f"{maes.mean():.4f} ± {maes.std():.4f} | {rmses.mean():.4f} ± {rmses.std():.4f} |"
                )

    cocok_hash = semua_hash == {hash_aktif}
    status_hash = "KONSISTEN 100%" if cocok_hash else f"PERHATIAN: ditemukan hash berbeda {sorted(semua_hash)}"
    status_test = "Data uji P07-P08 tersegel (`n_test = 0`, sesuai Sprint 1)" if not ada_test else "Mode `--final` aktif (`n_test > 0`)"

    konten = [
        "# Hasil Komparasi Tim 7 — Penghitung Repetisi Peregangan Meja Kerja (Ruang Cerdas 5 Volt)",
        "",
        f"- **Tugas aktif:** `{tugas}` (4 latihan peregangan dari data primer asli sesi 16 Nov 2026)",
        f"- **`data_hash` protokol beku:** `{hash_aktif}` ({status_hash})",
        f"- **Status data uji holdout:** {status_test}",
        "- **Split partisipan:** Latih `P01-P04` (224 klip), Validasi `P05-P06` (112 klip / 14 kondisi), Uji `P07-P08` (112 klip — belum disentuh).",
        "- **Catatan pembanding non-DL:** kolom `Parameter` untuk `pembanding_rf` menunjukkan total simpul (*tree nodes*) pada 200 pohon keputusan.",
        "",
        "## Perbandingan Kinerja Validasi (P05-P06)",
        "",
        *baris_utama,
        *bagian_multi_seed,
        "",
        "Rincian F1 per kelas, confusion matrix 4x4, kinerja `P05` vs `P06`, dan daftar kondisi validasi yang meleset tersedia pada `reports/analisis_kesalahan.md`.",
        "",
    ]

    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.write_text("\n".join(konten), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--hanya", nargs="*", default=None, help="NIM tertentu saja")
    ap.add_argument("--tanpa-baseline", action="store_true")
    ap.add_argument("--tanpa-pembanding", action="store_true")
    ap.add_argument("--rakit-saja", action="store_true", help="lewati pelatihan, langsung rakit analisis & tabel")
    a = ap.parse_args()

    anggota = sorted(
        p for p in (AKAR / "models").iterdir()
        if p.is_dir() and (p / "run.py").exists() and p.name != "TEMPLATE"
        and (a.hanya is None or p.name in a.hanya)
    )

    riwayat_seed: dict[str, list[dict[str, Any]]] = {}
    if not a.rakit_saja:
        if not a.tanpa_baseline:
            jalankan([sys.executable, "-m", "src.common.baseline", "--seed", str(a.seeds[0])])
        if not a.tanpa_pembanding:
            perintah_rf = [sys.executable, "-m", "src.pembanding.fitur_sendi_rf", "--seed", str(a.seeds[0])]
            if a.final:
                perintah_rf.append("--final")
            jalankan(perintah_rf)

        for m in anggota:
            for s in a.seeds:
                perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
                if a.final and s == a.seeds[-1]:
                    perintah.append("--final")
                jalankan(perintah)
                hasil = _baca_json(AKAR / "results" / m.name / "metrics.json")
                if hasil is not None:
                    riwayat_seed.setdefault(m.name, []).append(hasil)

    jalankan([sys.executable, "-m", "src.protokol.analisis_kesalahan"])

    urutan_kunci = ["baseline", "pembanding_rf"] + [m.name for m in anggota]
    out = rakit_laporan(riwayat_seed, urutan_kunci)
    print("Tabel komparasi berhasil dibuat ->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
