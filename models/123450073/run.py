"""Model Temporal Autoencoder untuk Penghitung Repetisi Peregangan Meja Kerja.

Jalur: Autoencoder (convolutional temporal denoising + representasi laten + regresi)
NIM: 123450073 — Monica Patricia Tanjung

Kasus Tim 7: regresi jumlah repetisi dari urutan pose 10 fps, 190 langkah waktu,
36 fitur sudut sendi.

Keputusan utama:
- Encoder konvolusi temporal (stride 2) memampatkan 190 frame menjadi representasi
  laten 8 dimensi; decoder merekonstruksi pose sebagai tugas bantu (multi-task).
- Latent 8 dipilih setelah uji latent 8/16/24: latent 8 val_MAE 0,2299;
  latent 16 0,2676; latent 24 0,2359 pada seed 1.
- Loss gabungan: rekonstruksi MSE (bobot 0,3) + regresi L1 (MAE). Bobot rekonstruksi
  kecil karena target utama adalah jumlah repetisi, bukan rekonstruksi pose.
- Representasi laten dipertahankan ke 12 bin waktu sebelum regresi agar informasi
  jumlah siklus gerakan tidak hilang.
- Target distandarkan dengan statistik data latih dan dikembalikan sebelum evaluasi.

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
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = "123450073"
JALUR = "ae"
EPOCHS = 80
PATIENCE = 20
BATCH = 8
LR = 1e-3
WD = 1e-4
LATENT = 8
BINS = 12
RECON_WEIGHT = 0.3


class TemporalAE(nn.Module):
    """Convolutional temporal autoencoder + regresi repetisi dari representasi laten."""

    def __init__(self, in_features: int = 36, latent: int = LATENT, bins: int = BINS):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_features, 24, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv1d(24, latent, kernel_size=5, stride=2, padding=2),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(latent, 24, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(24, in_features, kernel_size=4, stride=2, padding=1),
        )
        # 12 bin waktu mempertahankan informasi jumlah siklus gerakan.
        self.pool = nn.AdaptiveAvgPool1d(bins)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(latent * bins, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor):
        # x: [N, T, C]
        z = self.encoder(x.transpose(1, 2))       # [N, latent, T/4]
        recon = self.decoder(z).transpose(1, 2)   # [N, ~T, C]
        h = self.pool(z)
        return recon, self.head(h).squeeze(-1)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Augmentasi ringan untuk 40 sampel latih: shift waktu, noise, skala, dropout kanal."""
    b, t, c = x.shape
    if random.random() < 0.8:
        shift = random.randint(-10, 10)
        if shift:
            x = torch.roll(x, shifts=shift, dims=1)
    if random.random() < 0.8:
        x = x + 0.01 * torch.randn_like(x)
    if random.random() < 0.5:
        x = x * (0.9 + 0.2 * torch.rand(b, 1, 1))
    if random.random() < 0.3:
        mask = (torch.rand(b, 1, c) > 0.05).float()
        x = x * mask
    return x


def latih_dan_prediksi(seed: int, final: bool):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    Xtr, ytr, Xva, yva, Xte, _ = data.muat()
    ymu = float(ytr.mean())
    ysd = float(ytr.std())

    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor((ytr - ymu) / ysd, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    Xte_t = torch.tensor(Xte, dtype=torch.float32) if Xte is not None else None

    model = TemporalAE(in_features=Xtr.shape[2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.L1Loss()  # selaras dengan metrik utama MAE

    best = {"mae": float("inf"), "state": None, "epoch": 0}
    tanpa_perbaikan = 0
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        urut = torch.randperm(len(Xtr_t))
        for i in range(0, len(Xtr_t), BATCH):
            idx = urut[i:i + BATCH]
            xb = augment(Xtr_t[idx].clone())
            yb = ytr_t[idx]

            optimizer.zero_grad()
            recon, pred = model(xb)
            # Decoder menghasilkan panjang 192 untuk input 190; potong ke panjang asli.
            recon = recon[:, : xb.shape[1]]
            loss = (RECON_WEIGHT * nn.functional.mse_loss(recon, xb)
                    + criterion(pred, yb))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        scheduler.step()

        model.eval()
        with torch.no_grad():
            _, pred_val = model(Xva_t)
            pred_val = pred_val.numpy() * ysd + ymu
        mae = float(np.abs(yva - pred_val).mean())

        if mae < best["mae"]:
            best.update(mae=mae, state=copy.deepcopy(model.state_dict()), epoch=epoch)
            tanpa_perbaikan = 0
        else:
            tanpa_perbaikan += 1
            if tanpa_perbaikan >= PATIENCE:
                break

    durasi = time.time() - t0
    model.load_state_dict(best["state"])
    model.eval()
    with torch.no_grad():
        _, pred_val = model(Xva_t)
        pred_val = pred_val.numpy() * ysd + ymu
        pred_test = None
        if final and Xte_t is not None:
            _, pred_test = model(Xte_t)
            pred_test = pred_test.numpy() * ysd + ymu

    print(f"AE seed={seed}: best_epoch={best['epoch']} val_MAE={best['mae']:.4f} "
          f"durasi={durasi:.1f}s", flush=True)
    return pred_val, pred_test, best, durasi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    pred_val, pred_test, best, durasi = latih_dan_prediksi(a.seed, a.final)
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))

    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
        "--pred-val", str(out / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
    ]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    subprocess.run(perintah, check=True, cwd=AKAR, env=env)

    log = {
        "model": JALUR,
        "nim": NIM,
        "seed": a.seed,
        "arsitektur": "Conv1d(36->24->8, stride 2) encoder + ConvTranspose decoder + AdaptiveAvgPool1d(12) + MLP 96->32->1",
        "epoch_maks": EPOCHS,
        "patience": PATIENCE,
        "recon_weight": RECON_WEIGHT,
        "best_epoch": best["epoch"],
        "best_val_mae": round(float(best["mae"]), 6),
        "durasi_detik": round(float(durasi), 1),
        "catatan": "Checkpoint terbaik dipilih dari validation MAE; data uji P07/P08 tidak dipakai pada Sprint 1.",
    }
    (out / "training_log.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
