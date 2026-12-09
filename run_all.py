"""Satu perintah reproduksi tim — Tim 7 (Ruang Cerdas 5 Volt, Sprint 2 — #26).

    python run_all.py --seeds 1 2 3
    python run_all.py [--seeds 1 2 3] [--final] [--hanya <nim> ...] [--rakit-saja]

Menjalankan secara berurutan pada protokol data primer 16 Nov 2026 (status L2):
1. Baseline dosen (`src.common.baseline`) untuk seluruh seed
2. Pembanding non-DL biomekanik (`src.pembanding.fitur_sendi_rf`) untuk seluruh seed
3. Keempat model deep learning anggota (`models/<nim>/run.py`) untuk seluruh seed
4. Menyimpan ringkasan multi-seed `results/<kunci>/seeds_summary.json` (rerata ± sb)
5. Analisis kesalahan & diagnostik kelas sulit (`src.protokol.analisis`)
6. Perakitan tabel komparasi `reports/hasil_komparasi.md` dari berkas hasil valid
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


def _simpan_ringkasan_seed(kunci: str, daftar: list[dict[str, Any]]) -> None:
    if not daftar:
        return
    f1s = np.array([d["metrik"]["val_macro_f1"] for d in daftar], dtype=float)
    accs = np.array([d["metrik"]["val_acc"] for d in daftar], dtype=float)
    durs = np.array([float(d.get("durasi_detik", 0.0)) for d in daftar], dtype=float)
    ringkas = {
        "kunci": kunci,
        "model": daftar[-1].get("model", ""),
        "data_hash": daftar[-1].get("data_hash", ""),
        "seeds": [int(d.get("seed", 0)) for d in daftar],
        "n_seeds": len(daftar),
        "val_macro_f1_mean": round(float(f1s.mean()), 6),
        "val_macro_f1_std": round(float(f1s.std(ddof=0)), 6),
        "val_acc_mean": round(float(accs.mean()), 6),
        "val_acc_std": round(float(accs.std(ddof=0)), 6),
        "durasi_mean_detik": round(float(durs.mean()), 2),
        "per_seed": [
            {
                "seed": int(d.get("seed", 0)),
                "val_macro_f1": float(d["metrik"]["val_macro_f1"]),
                "val_acc": float(d["metrik"]["val_acc"]),
                "durasi_detik": float(d.get("durasi_detik", 0.0)),
                "n_val": int(d.get("n_val", 0)),
                "n_test": int(d.get("n_test", 0)),
            }
            for d in daftar
        ],
    }
    out = AKAR / "results" / kunci / "seeds_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ringkas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def rakit_laporan(
    riwayat_seed: dict[str, list[dict[str, Any]]],
    urutan_kunci: list[str],
) -> Path:
    hash_aktif = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    tugas = getattr(data, "TUGAS", "klasifikasi")
    analisis = _baca_json(AKAR / "reports" / "analisis_kesalahan.json") or {}
    model_analisis = analisis.get("model", {})

    # Muat ringkasan multi-seed tersimpan jika --rakit-saja dipakai
    ringkas_map: dict[str, dict[str, Any]] = {}
    for kunci in urutan_kunci:
        if kunci in riwayat_seed and riwayat_seed[kunci]:
            _simpan_ringkasan_seed(kunci, riwayat_seed[kunci])
        s = _baca_json(AKAR / "results" / kunci / "seeds_summary.json")
        if s is not None:
            ringkas_map[kunci] = s

    semua_hash: set[str] = set()
    ada_test = False

    baris_multi: list[str] = [
        "| Model / Anggota | Jalur | Seeds | Val Macro-F1 (mean ± std) | Val Acc (mean ± std) | Voting Kondisi (14) | Parameter / Simpul | Latensi (ms) | Durasi Mean (s) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    baris_akhir: list[str] = [
        "| Model / Anggota | Jalur | Seed Aktif (`metrics.json`) | Val Macro-F1 | Val Acc | Perangkat |",
        "|---|---|---:|---:|---:|---|",
    ]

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
        perangkat = met.get("perangkat", "")
        f1 = float(mt.get("val_macro_f1", float("nan")))
        acc = float(mt.get("val_acc", float("nan")))

        rk = model_analisis.get(kunci, {}).get("ringkas_kondisi")
        kond_str = f"{rk['kondisi_benar']}/{rk['kondisi_total']} ({rk['akurasi_kondisi']:.4f})" if rk else "-"

        rs = ringkas_map.get(kunci)
        if rs and rs.get("n_seeds", 0) >= 1:
            seeds_txt = ",".join(str(x) for x in rs["seeds"])
            f1_ms = f"{rs['val_macro_f1_mean']:.4f} ± {rs['val_macro_f1_std']:.4f}"
            acc_ms = f"{rs['val_acc_mean']:.4f} ± {rs['val_acc_std']:.4f}"
            dur_ms = _format_float(rs.get("durasi_mean_detik"), 1)
        else:
            seeds_txt = str(seed)
            f1_ms = f"{f1:.4f} ± 0.0000"
            acc_ms = f"{acc:.4f} ± 0.0000"
            dur_ms = _format_float(met.get("durasi_detik", 0.0), 1)

        baris_multi.append(
            f"| {label} | `{jalur}` | `{seeds_txt}` | {f1_ms} | {acc_ms} | {kond_str} | "
            f"{param_str} | {lat_str} | {dur_ms} |"
        )
        baris_akhir.append(
            f"| {label} | `{jalur}` | {seed} | {f1:.4f} | {acc:.4f} | {perangkat} |"
        )

    cocok_hash = semua_hash == {hash_aktif}
    status_hash = "KONSISTEN 100%" if cocok_hash else f"PERHATIAN: ditemukan hash berbeda {sorted(semua_hash)}"
    status_test = (
        "Data uji holdout `P07-P08` tersegel (`n_test = 0`, patuh aturan Sprint 2)"
        if not ada_test
        else "Mode `--final` aktif (`n_test > 0`)"
    )

    konten = [
        "# Hasil Komparasi Tim 7 — Sprint 2 (Ruang Cerdas 5 Volt)",
        "",
        f"- **Tugas aktif:** `{tugas}` (4 latihan peregangan dari data primer asli sesi 16 Nov 2026, status protokol **L2**)",
        f"- **`data_hash` protokol beku:** `{hash_aktif}` ({status_hash})",
        f"- **Status data uji holdout:** {status_test}",
        "- **Split partisipan:** Latih `P01-P04` (224 klip), Validasi `P05-P06` (112 klip / 14 kondisi), Uji `P07-P08` (112 klip — belum disentuh).",
        "- **Catatan pembanding non-DL:** kolom `Parameter / Simpul` untuk `pembanding_rf` menunjukkan total simpul (*tree nodes*) pada 200 pohon keputusan; pembanding non-DL & baseline menjadi batas bawah komparasi.",
        "",
        "## 1. Perbandingan Kinerja Validasi Multi-Seed (`mean ± std`)",
        "",
        *baris_multi,
        "",
        "## 2. Snapshot Berkas Baku `results/*/metrics.json` (Seed Terakhir Terverifikasi)",
        "",
        *baris_akhir,
        "",
        "Rincian F1 per kelas, confusion matrix 4x4, diagnostik pasangan sulit (`pergelangan ↔ angkat lengan` & `leher ↔ putar bahu`), dan kinerja `P05` vs `P06` tersedia pada `reports/analisis_kesalahan.md`.",
        "",
    ]

    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    out.write_text("\n".join(konten), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true", help="pengumpulan akhir saja: DILARANG di Sprint 2")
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
            for s in a.seeds:
                jalankan([sys.executable, "-m", "src.common.baseline", "--seed", str(s)])
                hasil = _baca_json(AKAR / "results" / "baseline" / "metrics.json")
                if hasil is not None:
                    riwayat_seed.setdefault("baseline", []).append(hasil)

        if not a.tanpa_pembanding:
            for s in a.seeds:
                perintah_rf = [sys.executable, "-m", "src.pembanding.fitur_sendi_rf", "--seed", str(s)]
                if a.final and s == a.seeds[-1]:
                    perintah_rf.append("--final")
                jalankan(perintah_rf)
                hasil = _baca_json(AKAR / "results" / "pembanding_rf" / "metrics.json")
                if hasil is not None:
                    riwayat_seed.setdefault("pembanding_rf", []).append(hasil)

        for m in anggota:
            for s in a.seeds:
                perintah = [sys.executable, str(m / "run.py"), "--seed", str(s)]
                if a.final and s == a.seeds[-1]:
                    perintah.append("--final")
                jalankan(perintah)
                hasil = _baca_json(AKAR / "results" / m.name / "metrics.json")
                if hasil is not None:
                    riwayat_seed.setdefault(m.name, []).append(hasil)

    jalankan([sys.executable, "-m", "src.protokol.analisis"])

    urutan_kunci = ["baseline", "pembanding_rf"] + [m.name for m in anggota]
    out = rakit_laporan(riwayat_seed, urutan_kunci)
    print("Tabel komparasi berhasil dibuat ->", out.relative_to(AKAR))


if __name__ == "__main__":
    main()
