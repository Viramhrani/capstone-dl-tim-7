"""Model Temporal Patchify Transformer Encoder untuk Klasifikasi 4 Latihan Peregangan.

Jalur: Transformer (Patchify Self-Attention — Modul 09)
NIM: 123450070 — Salsabila Putri Maharani

Masukan: klip urutan pose 33 titik MediaPipe ter-ringkas [N, 40, 36]
(4,0 detik @ 10 fps) dipotong menjadi 8 token gerak berukuran 5 frame x 36 fitur (180 nilai).
Keluaran: 4 kelas latihan peregangan.

Penggunaan:
    python models/123450070/run.py --seed 1
    python models/123450070/run.py --seed 1 --final   # Sprint 2, sekali untuk data uji
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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

NIM = "123450070"
JALUR = "trf"
N_KELAS = 4
EPOCHS = 120
PATIENCE = 25
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-3
PATCH = 5
D_MODEL = 48
NHEAD = 4


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def pos_encoding(n_token: int, d_model: int) -> torch.Tensor:
    pe = torch.zeros(n_token, d_model)
    pos = torch.arange(n_token, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


class PatchTransformerKlasifikasi(nn.Module):
    """Patchify 5 frame -> proyeksi linear -> 1 lapis Pre-Norm TransformerEncoder -> MLP 4 kelas."""

    def __init__(self, in_ch: int = 36, seq_len: int = 40, n_kelas: int = N_KELAS) -> None:
        super().__init__()
        self.patch = PATCH
        self.n_token = seq_len // PATCH
        self.proyeksi = nn.Sequential(
            nn.Linear(PATCH * in_ch, D_MODEL),
            nn.LayerNorm(D_MODEL),
        )
        self.register_buffer("pe", pos_encoding(self.n_token, D_MODEL))
        lapis = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=NHEAD,
            dim_feedforward=D_MODEL * 2,
            dropout=0.15,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(lapis, num_layers=1, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(D_MODEL)
        self.kepala = nn.Sequential(
            nn.Linear(D_MODEL * 2, 48),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(48, n_kelas),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        n_tok = T // self.patch
        xp = x[:, : n_tok * self.patch, :].reshape(B, n_tok, self.patch * C)
        h = self.proyeksi(xp) + self.pe[:, :n_tok, :]
        h = self.norm(self.encoder(h))
        feat = torch.cat([h.mean(dim=1), h.max(dim=1).values], dim=1)
        return self.kepala(feat)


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

    model = PatchTransformerKlasifikasi(in_ch=Xtr.shape[2], seq_len=Xtr.shape[1], n_kelas=N_KELAS)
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
    }
    print(
        f"TRF seed={seed}: best_epoch={best['epoch']} val_F1={best['f1']:.4f} "
        f"val_acc={best['acc']:.4f} param={n_param} lat={latensi_ms:.2f}ms durasi={durasi:.1f}s"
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
        "arsitektur": "Patchify(5 frame -> 8 token) + Linear(180->48) + 1-layer PreNorm TransformerEncoder(4 head) + MLP(96->48->4)",
        "epoch_maks": EPOCHS,
        "patience": PATIENCE,
        "durasi_detik": round(float(durasi), 1),
        **info,
        "catatan": "Sprint 1 klasifikasi 4 latihan pada pose 33 titik asli 16 Nov; data uji P07-P08 tidak dipakai.",
    }
    (out / "training_log.json").write_text(json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
