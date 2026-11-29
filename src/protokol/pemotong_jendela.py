"""Modul Pemotong Jendela dan Segmentasi Sekuens — Kasus Tim 7 (Ruang Cerdas 5V).

Fungsi:
1. Pemotongan detik awal (trimming inisiasi).
2. Segmentasi jendela geser (sliding window) untuk klasifikasi aktivitas.
3. Partisi data per kelompok partisipan independen (GroupKFold split).
"""
from __future__ import annotations

import numpy as np


def potong_detik_awal(X: np.ndarray, detik_awal: float = 1.0, fps: int = 10) -> np.ndarray:
    """Membuang n detik pertama dari setiap sekuens untuk mengeliminasi masa transisi/inisiasi."""
    frame_dibuang = int(detik_awal * fps)
    if X.ndim < 2 or X.shape[1] <= frame_dibuang:
        raise ValueError(f"Panjang sekuens ({X.shape[1]} frame) terlalu pendek untuk dipotong {frame_dibuang} frame.")
    return X[:, frame_dibuang:, ...]


def buat_jendela_geser(
    X: np.ndarray,
    panjang_jendela: int = 50,
    langkah: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Membuat jendela bergeser sepanjang urutan waktu.

    Args:
        X: Tensor sekuens berukuran [N, T, D]
        panjang_jendela: Panjang frame per jendela (contoh: 50 frame = 5.0 detik)
        langkah: Lompatan frame per jendela (contoh: 25 frame = 2.5 detik)

    Returns:
        X_jendela: [N_total, panjang_jendela, D]
        indeks_asal: Indeks sampel asal untuk setiap jendela
    """
    N, T, D = X.shape
    if T < panjang_jendela:
        raise ValueError(f"Panjang sekuens {T} lebih pendek dari panjang jendela {panjang_jendela}")

    jendela_list = []
    indeks_list = []
    for i in range(N):
        for start in range(0, T - panjang_jendela + 1, langkah):
            end = start + panjang_jendela
            jendela_list.append(X[i, start:end, :])
            indeks_list.append(i)

    return np.array(jendela_list, dtype=X.dtype), np.array(indeks_list, dtype=np.int64)


def split_partisipan(
    X: np.ndarray,
    y: np.ndarray,
    partisipan: np.ndarray,
    latih_ids: list[str] | None = None,
    val_ids: list[str] | None = None,
    uji_ids: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Membagi data berdasarkan ID partisipan secara independen (mencegah data leakage)."""
    if latih_ids is None:
        latih_ids = ["P01", "P02", "P03", "P04", "P05"]
    if val_ids is None:
        val_ids = ["P06"]
    if uji_ids is None:
        uji_ids = ["P07", "P08"]

    mask_tr = np.isin(partisipan, latih_ids)
    mask_va = np.isin(partisipan, val_ids)
    mask_te = np.isin(partisipan, uji_ids)

    return (
        X[mask_tr], y[mask_tr],
        X[mask_va], y[mask_va],
        X[mask_te], y[mask_te],
    )


if __name__ == "__main__":
    # Uji verifikasi pemotong jendela pada data tiruan / dataset
    print("Menguji pemotong_jendela.py...")
    X_sim = np.random.randn(64, 200, 36).astype(np.float32)
    X_trim = potong_detik_awal(X_sim, detik_awal=1.0, fps=10)
    print("X_sim shape :", X_sim.shape)
    print("X_trim shape:", X_trim.shape, "(10 frame awal terbuang)")
    assert X_trim.shape == (64, 190, 36), "Pemotongan awal gagal!"

    X_win, idx_asal = buat_jendela_geser(X_trim, panjang_jendela=50, langkah=25)
    print("X_win shape :", X_win.shape, "(jendela geser 50 frame)")
    assert X_win.shape[1:] == (50, 36), "Ukuran jendela salah!"
    print("✓ Seluruh pengujian modul pemotong jendela berhasil.")
