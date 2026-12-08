"""Model Temporal Convolutional Autoencoder untuk Klasifikasi 4 Latihan Peregangan (Sprint 2 — #23).

Jalur: Autoencoder (Conv1d denoising representation learning + kepala klasifikasi)
NIM: 123450073 — Monica Patricia Tanjung

Penyempurnaan Sprint 2 atas temuan Sprint 1 (#47 P05 z-score bahu 171,76 & val_recon_mse=12,56):
- Mengganti BatchNorm1d -> GroupNorm(4, C) agar representasi laten kebal terhadap lonjakan
  lintas partisipan.
- Menambahkan pemangkasan outlier z-score ringan clamp(-10, 10) di sisi model & target
  rekonstruksi bersih agar MSE rekonstruksi tetap terkalibrasi.
- Menyediakan sakelar ablation: --norm (group|batch), --recon-weight, --latent (8|12|24),
  --tanpa-koreksi (A0 vs A1), --clip, dan --out-dir.

Penggunaan:
    python models/123450073/run.py --seed 1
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

NIM = "123450073"
JALUR = "ae"
N_KELAS = 4
EPOCHS = 120
PATIENCE = 25
BATCH_SIZE = 32
LR = 1.5e-3
WEIGHT_DECAY = 1e-3
LATENT = 12
RECON_WEIGHT = 0.15
DEFAULT_CLIP = 10.0


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def _norm_layer(tipe: str, ch: int) -> nn.Module:
    if tipe == "batch":
        return nn.BatchNorm1d(ch)
    g = 4 if ch % 4 == 0 else 2
    return nn.GroupNorm(g, ch)


class TemporalAEKlasifikasi(nn.Module):
    """Encoder Conv1d (36->24->latent, stride 2) + Decoder rekonstruksi + kepala klasifikasi 4 kelas."""

    def __init__(
        self,
        in_ch: int = 36,
        latent: int = LATENT,
        n_kelas: int = N_KELAS,
        norm: str = "group",
        clip_val: float = DEFAULT_CLIP,
    ) -> None:
        super().__init__()
        self.clip_val = float(clip_val)
        self.encoder = nn.Sequential(
            nn.Conv1d(in_ch, 24, kernel_size=5, stride=2, padding=2),
            _norm_layer(norm, 24),
            nn.ReLU(),
            nn.Conv1d(24, latent, kernel_size=5, stride=2, padding=2),
            _norm_layer(norm, latent),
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
        if self.clip_val > 0:
            x = torch.clamp(x, -self.clip_val, self.clip_val)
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


def latih_pada_split(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xva: np.ndarray,
    yva: np.ndarray,
    Xte: np.ndarray | None = None,
    seed: int = 1,
    norm: str = "group",
    latent: int = LATENT,
    recon_weight: float = RECON_WEIGHT,
    clip_val: float = DEFAULT_CLIP,
) -> tuple[TemporalAEKlasifikasi, np.ndarray, np.ndarray | None, dict, float]:
    set_seed(seed)
    t0 = time.time()
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    Xte_t = torch.tensor(Xte, dtype=torch.float32) if Xte is not None else None

    model = TemporalAEKlasifikasi(
        in_ch=Xtr.shape[2],
        latent=latent,
        n_kelas=N_KELAS,
        norm=norm,
        clip_val=clip_val,
    )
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
            x_clean = torch.clamp(Xtr_t[b], -clip_val, clip_val) if clip_val > 0 else Xtr_t[b]
            xb = augmentasi(x_clean)
            opt.zero_grad()
            logits, recon = model(xb)
            loss = ce_fn(logits, ytr_t[b]) + recon_weight * mse_fn(recon, x_clean)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            x_va_target = torch.clamp(Xva_t, -clip_val, clip_val) if clip_val > 0 else Xva_t
            logits_v, recon_v = model(Xva_t)
            pred = logits_v.argmax(dim=1).numpy()
            f1 = macro_f1_np(yva, pred)
            acc = float((pred == yva).mean())
            rmse_v = float(mse_fn(recon_v, x_va_target).item())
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
        "norm": norm,
        "latent": latent,
        "recon_weight": recon_weight,
        "clip": clip_val,
    }
    return model, pred_val, pred_test, info, durasi


def latih_dan_prediksi(
    seed: int,
    final: bool,
    norm: str = "group",
    latent: int = LATENT,
    recon_weight: float = RECON_WEIGHT,
    clip_val: float = DEFAULT_CLIP,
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
        latent=latent,
        recon_weight=recon_weight,
        clip_val=clip_val,
    )
    info["koreksi"] = koreksi
    print(
        f"AE seed={seed} [norm={norm}, lat={latent}, w={recon_weight}, clip={clip_val}, A1={koreksi}]: "
        f"best_epoch={info['best_epoch']} val_F1={info['best_val_macro_f1']:.4f} "
        f"val_acc={info['best_val_acc']:.4f} recon_mse={info['val_recon_mse']:.4f} "
        f"param={info['parameter']} lat={info['latensi_ms']:.2f}ms durasi={durasi:.1f}s"
    )
    return pred_val, pred_test, info, durasi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="pengumpulan akhir saja: DILARANG di Sprint 2")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--norm", choices=["group", "batch"], default="group")
    ap.add_argument("--latent", type=int, choices=[8, 12, 24], default=LATENT)
    ap.add_argument("--recon-weight", type=float, default=RECON_WEIGHT)
    ap.add_argument("--clip", type=float, default=DEFAULT_CLIP)
    ap.add_argument("--tanpa-koreksi", action="store_true", help="mode A0 sebelum koreksi 28-46s")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()

    koreksi = not a.tanpa_koreksi
    pred_val, pred_test, info, durasi = latih_dan_prediksi(
        a.seed,
        a.final,
        norm=a.norm,
        latent=a.latent,
        recon_weight=a.recon_weight,
        clip_val=a.clip,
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
            f"Conv1d(36->24->{a.latent}, stride 2) + {'GroupNorm(4)' if a.norm == 'group' else 'BatchNorm1d'} "
            f"+ Clamp(±{a.clip:g}) + ConvTranspose1d decoder (bobot {a.recon_weight}) "
            f"+ MeanMaxPool({a.latent * 2}) + MLP(->48->4)"
        ),
        "epoch_maks": EPOCHS,
        "patience": PATIENCE,
        "durasi_detik": round(float(durasi), 1),
        **info,
        "catatan": "Sprint 2 penyempurnaan Autoencoder (GroupNorm + z-score clamp) pada pose 33 titik 16 Nov; holdout P07-P08 tersegel.",
    }
    (out / "training_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
