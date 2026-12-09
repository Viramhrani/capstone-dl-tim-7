"""Model 1D-CNN Temporal Multi-Dilation untuk Klasifikasi 4 Latihan Peregangan (Sprint 2 — #20).

Jalur: CNN (1D Temporal Convolution — Modul 05)
NIM: 122450129 — Vira Putri Maharani

Penyempurnaan Sprint 2 atas temuan Sprint 1 (#47 P05 z-score bahu 171,76):
- Mengganti BatchNorm1d -> GroupNorm(8, C) (normalisasi per sampel, kebal pergeseran antar-partisipan).
- Menambahkan pemangkasan outlier z-score ringan clamp(-10, 10) di sisi model tanpa mengubah data_hash.
- Menyediakan sakelar ablation: --norm (group|batch), --dilation (multi|standar),
  --fitur (semua|sudut), --tanpa-koreksi (A0 vs A1), --clip, dan --out-dir.

Penggunaan:
    python models/122450129/run.py --seed 1
    python models/122450129/run.py --seed 1 --norm batch --clip 0 --out-dir results/ablation_tmp
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = "122450129"
JALUR = "cnn"
N_KELAS = 4
EPOCHS = 120
PATIENCE = 25
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-3
BINS = 4
DEFAULT_CLIP = 10.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def _norm_layer(tipe: str, ch: int) -> nn.Module:
    if tipe == "batch":
        return nn.BatchNorm1d(ch)
    return nn.GroupNorm(8, ch)


class TemporalCNN(nn.Module):
    """3 blok Conv1d multi-dilation (1, 2, 4) + GroupNorm/BatchNorm + dual pooling (avg+max 4 bin) + MLP."""

    def __init__(
        self,
        in_ch: int = 36,
        n_kelas: int = N_KELAS,
        bins: int = BINS,
        norm: str = "group",
        dilation_mode: str = "multi",
        clip_val: float = DEFAULT_CLIP,
    ) -> None:
        super().__init__()
        self.clip_val = float(clip_val)
        d1, d2, d3 = (1, 2, 4) if dilation_mode == "multi" else (1, 1, 1)
        p1, p2, p3 = (2 * d1, 2 * d2, 1 * d3)
        self.blok = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=5, padding=p1, dilation=d1),
            _norm_layer(norm, 32),
            nn.ReLU(),
            nn.Dropout1d(0.15),
            nn.Conv1d(32, 48, kernel_size=5, padding=p2, dilation=d2),
            _norm_layer(norm, 48),
            nn.ReLU(),
            nn.Dropout1d(0.15),
            nn.Conv1d(48, 48, kernel_size=3, padding=p3, dilation=d3),
            _norm_layer(norm, 48),
            nn.ReLU(),
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(bins)
        self.max_pool = nn.AdaptiveMaxPool1d(bins)
        self.kepala = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(48 * bins * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, n_kelas),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.clip_val > 0:
            x = torch.clamp(x, -self.clip_val, self.clip_val)
        h = self.blok(x.transpose(1, 2))
        p = torch.cat([self.avg_pool(h), self.max_pool(h)], dim=1)
        return self.kepala(p)


def augmentasi(xb: torch.Tensor) -> torch.Tensor:
    """Augmentasi ringan khusus batch latih untuk ketahanan lintas-partisipan."""
    shift = random.randint(-3, 3)
    if shift != 0:
        xb = torch.roll(xb, shifts=shift, dims=1)
    skala = torch.empty((xb.size(0), 1, 1)).uniform_(0.90, 1.10)
    xb = xb * skala + 0.03 * torch.randn_like(xb)
    mask = (torch.rand((xb.size(0), 1, xb.size(2))) > 0.05).float()
    return xb * mask


def macro_f1_np(y_true: np.ndarray, y_pred: np.ndarray, k: int = N_KELAS) -> float:
    skor = []
    for c in range(k):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        skor.append(0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn))
    return float(np.mean(skor))


def ukur_latensi_ms(model: nn.Module, contoh: torch.Tensor, ulang: int = 50) -> float:
    model.eval()
    x1 = contoh[:1]
    with torch.no_grad():
        for _ in range(5):
            model(x1)
        t0 = time.perf_counter()
        for _ in range(ulang):
            model(x1)
        return (time.perf_counter() - t0) * 1000.0 / ulang


def pilih_fitur(X: np.ndarray, mode: str) -> np.ndarray:
    if mode == "sudut":
        return X[:, :, list(data.INDEKS_SUDUT_12)]
    if mode == "tanpa_bahu":
        return X[:, :, list(data.INDEKS_TANPA_JANGKAR_BAHU_34)]
    return X


def latih_pada_split(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    Xte: np.ndarray | None = None,
    seed: int = 1,
    norm: str = "group",
    dilation_mode: str = "multi",
    clip_val: float = DEFAULT_CLIP,
    fitur_mode: str = "semua",
) -> tuple[TemporalCNN, np.ndarray, np.ndarray | None, dict, float]:
    set_seed(seed)
    t0 = time.time()
    Xtr_u = pilih_fitur(Xtr, fitur_mode)
    Xva_u = pilih_fitur(Xva, fitur_mode)
    Xte_u = pilih_fitur(Xte, fitur_mode) if Xte is not None else None

    Xtr_t = torch.tensor(Xtr_u, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xva_t = torch.tensor(Xva_u, dtype=torch.float32)
    Xte_t = torch.tensor(Xte_u, dtype=torch.float32) if Xte_u is not None else None

    model = TemporalCNN(
        in_ch=Xtr_u.shape[2],
        n_kelas=N_KELAS,
        bins=BINS,
        norm=norm,
        dilation_mode=dilation_mode,
        clip_val=clip_val,
    )
    n_param = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = {"f1": -1.0, "acc": 0.0, "epoch": 0, "state": copy.deepcopy(model.state_dict())}
    no_imp = 0
    n = len(Xtr_t)

    for ep in range(1, EPOCHS + 1):
        model.train()
        idx = torch.randperm(n)
        for i in range(0, n, BATCH_SIZE):
            b = idx[i : i + BATCH_SIZE]
            xb = augmentasi(Xtr_t[b])
            opt.zero_grad()
            loss = loss_fn(model(xb), ytr_t[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            pred = model(Xva_t).argmax(dim=1).numpy()
            f1 = macro_f1_np(yva, pred)
            acc = float((pred == yva).mean())
        if f1 > best["f1"] + 1e-5 or (abs(f1 - best["f1"]) <= 1e-5 and acc > best["acc"]):
            best = {"f1": f1, "acc": acc, "epoch": ep, "state": copy.deepcopy(model.state_dict())}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= PATIENCE:
                break

    model.load_state_dict(best["state"])
    model.eval()
    durasi = time.time() - t0
    latensi_ms = ukur_latensi_ms(model, Xva_t)

    with torch.no_grad():
        pred_val = model(Xva_t).argmax(dim=1).numpy().astype(np.int64)
        pred_test = model(Xte_t).argmax(dim=1).numpy().astype(np.int64) if Xte_t is not None else None

    info = {
        "best_epoch": best["epoch"],
        "best_val_macro_f1": round(best["f1"], 6),
        "best_val_acc": round(best["acc"], 6),
        "parameter": int(n_param),
        "latensi_ms": round(latensi_ms, 3),
        "norm": norm,
        "dilation": dilation_mode,
        "clip": clip_val,
        "fitur": fitur_mode,
    }
    return model, pred_val, pred_test, info, durasi


def latih_dan_prediksi(
    seed: int,
    final: bool,
    norm: str = "group",
    dilation_mode: str = "multi",
    clip_val: float = DEFAULT_CLIP,
    fitur_mode: str = "semua",
    koreksi: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, dict, float]:
    Xtr, ytr, Xva, yva, Xte, _ = data.muat(koreksi=koreksi)
    _, pred_val, pred_test, info, durasi = latih_pada_split(
        Xtr,
        ytr,
        Xva,
        yva,
        Xte if final else None,
        seed=seed,
        norm=norm,
        dilation_mode=dilation_mode,
        clip_val=clip_val,
        fitur_mode=fitur_mode,
    )
    info["koreksi"] = koreksi
    print(
        f"CNN seed={seed} [norm={norm}, dil={dilation_mode}, clip={clip_val}, fitur={fitur_mode}, A1={koreksi}]: "
        f"best_epoch={info['best_epoch']} val_F1={info['best_val_macro_f1']:.4f} "
        f"val_acc={info['best_val_acc']:.4f} param={info['parameter']} "
        f"lat={info['latensi_ms']:.2f}ms durasi={durasi:.1f}s"
    )
    return pred_val, pred_test, info, durasi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="pengumpulan akhir saja: DILARANG di Sprint 2")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--norm", choices=["group", "batch"], default="group")
    ap.add_argument("--dilation", choices=["multi", "standar"], default="multi")
    ap.add_argument("--clip", type=float, default=DEFAULT_CLIP)
    ap.add_argument("--fitur", choices=["semua", "sudut", "tanpa_bahu"], default="semua")
    ap.add_argument("--tanpa-koreksi", action="store_true", help="mode A0 sebelum koreksi 28-46s")
    ap.add_argument("--out-dir", default=None, help="folder luaran khusus ablation agar tidak menimpa results/122450129")
    a = ap.parse_args()

    koreksi = not a.tanpa_koreksi
    pred_val, pred_test, info, durasi = latih_dan_prediksi(
        a.seed,
        a.final,
        norm=a.norm,
        dilation_mode=a.dilation,
        clip_val=a.clip,
        fitur_mode=a.fitur,
        koreksi=koreksi,
    )
    out = Path(a.out_dir) if a.out_dir else (AKAR / "results" / NIM)
    if not out.is_absolute():
        out = AKAR / out
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", pred_val)

    if koreksi:
        perintah = [
            sys.executable, "-m", "src.common.evaluate",
            "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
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

    log = {
        "model": JALUR,
        "nim": NIM,
        "seed": a.seed,
        "tugas": data.TUGAS,
        "arsitektur": (
            f"3 x Conv1d {'multi-dilation (1,2,4)' if a.dilation == 'multi' else 'standar (1,1,1)'} "
            f"+ {'GroupNorm(8)' if a.norm == 'group' else 'BatchNorm1d'} "
            f"+ Clamp(±{a.clip:g}) + DualPool(avg+max, 4 bin) + MLP(384->64->4)"
        ),
        "epoch_maks": EPOCHS,
        "patience": PATIENCE,
        "durasi_detik": round(float(durasi), 1),
        **info,
        "catatan": "Sprint 2 penyempurnaan CNN (GroupNorm + z-score clamp) pada pose 33 titik 16 Nov; holdout P07-P08 tersegel.",
    }
    (out / "training_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
