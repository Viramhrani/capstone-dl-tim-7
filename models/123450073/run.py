"""Model Temporal Convolutional Autoencoder untuk Klasifikasi 4 Latihan Peregangan.

Jalur: Autoencoder (Conv1d denoising representation learning + kepala klasifikasi)
NIM: 123450073 — Monica Patricia Tanjung

Masukan: klip urutan pose 33 titik MediaPipe ter-ringkas [N, 40, 36]
(4,0 detik @ 10 fps) dari sesi asli 16 Nov 2026.
Encoder memampatkan sekuens ke representasi laten berdimensi 12; decoder merekonstruksi
pose bersih (bobot loss MSE 0,3) sementara kepala klasifikasi memprediksi 4 jenis latihan.

Penggunaan:
    python models/123450073/run.py --seed 1
    python models/123450073/run.py --seed 1 --final   # Sprint 2, sekali untuk data uji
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
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = "123450073"
JALUR = "ae"
N_KELAS = 4
EPOCHS = 120
PATIENCE = 25
BATCH_SIZE = 32
LR = 1.5e-3
WEIGHT_DECAY = 1e-3
LATENT = 12
RECON_WEIGHT = 0.30


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


class TemporalAEKlasifikasi(nn.Module):
    """Encoder Conv1d (36->24->12, stride 2) + Decoder rekonstruksi + kepala klasifikasi 4 kelas."""

    def __init__(self, in_ch: int = 36, latent: int = LATENT, n_kelas: int = N_KELAS) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_ch, 24, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(24),
            nn.ReLU(),
            nn.Conv1d(24, latent, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(latent),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent, 24, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(24, in_ch, kernel_size=4, stride=2, padding=1),
        )
        self.kepala = nn.Sequential(
            nn.Linear(latent * 2, 48),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(48, n_kelas),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xt = x.transpose(1, 2)               # [B, C, T=40]
        z = self.encoder(xt)                 # [B, latent, 10]
        recon = self.decoder(z)[:, :, : xt.size(2)].transpose(1, 2)
        feat = torch.cat([z.mean(dim=2), z.max(dim=2).values], dim=1)
        logits = self.kepala(feat)
        return logits, recon


def augmentasi(xb: torch.Tensor) -> torch.Tensor:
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


def latih_dan_prediksi(seed: int, final: bool) -> tuple[np.ndarray, np.ndarray | None, dict, float]:
    set_seed(seed)
    t0 = time.time()
    Xtr, ytr, Xva, yva, Xte, _ = data.muat()
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    Xte_t = torch.tensor(Xte, dtype=torch.float32) if (final and Xte is not None) else None

    model = TemporalAEKlasifikasi(in_ch=Xtr.shape[2], latent=LATENT, n_kelas=N_KELAS)
    n_param = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ce_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    mse_fn = nn.MSELoss()

    best = {"f1": -1.0, "acc": 0.0, "epoch": 0, "recon_mse": 0.0, "state": copy.deepcopy(model.state_dict())}
    no_imp = 0
    n = len(Xtr_t)

    for ep in range(1, EPOCHS + 1):
        model.train()
        idx = torch.randperm(n)
        for i in range(0, n, BATCH_SIZE):
            b = idx[i : i + BATCH_SIZE]
            x_clean = Xtr_t[b]
            xb = augmentasi(x_clean)
            opt.zero_grad()
            logits, recon = model(xb)
            loss = ce_fn(logits, ytr_t[b]) + RECON_WEIGHT * mse_fn(recon, x_clean)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            logits_v, recon_v = model(Xva_t)
            pred = logits_v.argmax(dim=1).numpy()
            f1 = macro_f1_np(yva, pred)
            acc = float((pred == yva).mean())
            rmse_v = float(mse_fn(recon_v, Xva_t).item())
        if f1 > best["f1"] + 1e-5 or (abs(f1 - best["f1"]) <= 1e-5 and acc > best["acc"]):
            best = {
                "f1": f1, "acc": acc, "epoch": ep, "recon_mse": rmse_v,
                "state": copy.deepcopy(model.state_dict()),
            }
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
        pred_val = model(Xva_t)[0].argmax(dim=1).numpy().astype(np.int64)
        pred_test = model(Xte_t)[0].argmax(dim=1).numpy().astype(np.int64) if Xte_t is not None else None

    info = {
        "best_epoch": best["epoch"],
        "best_val_macro_f1": round(best["f1"], 6),
        "best_val_acc": round(best["acc"], 6),
        "val_recon_mse": round(best["recon_mse"], 6),
        "parameter": int(n_param),
        "latensi_ms": round(latensi_ms, 3),
    }
    print(
        f"AE seed={seed}: best_epoch={best['epoch']} val_F1={best['f1']:.4f} "
        f"val_acc={best['acc']:.4f} recon_mse={best['recon_mse']:.4f} "
        f"param={n_param} lat={latensi_ms:.2f}ms durasi={durasi:.1f}s"
    )
    return pred_val, pred_test, info, durasi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    pred_val, pred_test, info, durasi = latih_dan_prediksi(a.seed, a.final)
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", pred_val)

    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
        "--pred-val", str(out / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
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
        "arsitektur": "Conv1d(36->24->12, stride 2) encoder + ConvTranspose1d decoder (bobot 0,3) + MeanMaxPool(24) + MLP(24->48->4)",
        "epoch_maks": EPOCHS,
        "patience": PATIENCE,
        "recon_weight": RECON_WEIGHT,
        "durasi_detik": round(float(durasi), 1),
        **info,
        "catatan": "Sprint 1 klasifikasi 4 latihan pada pose 33 titik asli 16 Nov; data uji P07-P08 tidak dipakai.",
    }
    (out / "training_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
