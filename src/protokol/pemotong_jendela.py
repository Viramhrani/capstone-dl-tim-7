"""Modul Pemotong Jendela dan Segmentasi Sekuens — Kasus Tim 7 (Ruang Cerdas 5V).

Fungsi:
1. Pemotongan detik awal (trimming transisi).
2. Pemilahan kondisi bersih dalam blok (membuang kondisi ekor blok yang melewati jeda ganti partisipan).
3. Segmentasi jendela geser (sliding window) untuk klasifikasi 4 jenis latihan peregangan.
4. Partisi data per kelompok partisipan independen (mencegah data leakage).
"""
from __future__ import annotations

import numpy as np


def potong_detik_awal(X: np.ndarray, detik_awal: float = 1.0, fps: int = 10) -> np.ndarray:
    """Membuang n detik pertama dari setiap sekuens untuk mengeliminasi masa transisi/inisiasi."""
    frame_dibuang = int(round(detik_awal * fps))
    if X.ndim < 2 or X.shape[1] <= frame_dibuang:
        raise ValueError(
            f"Panjang sekuens ({X.shape[1]} frame) terlalu pendek untuk dipotong {frame_dibuang} frame."
        )
    return X[:, frame_dibuang:, ...]


def pilih_kondisi_dalam_blok(
    no_kondisi: np.ndarray,
    posisi_maks_dalam_blok: int = 6,
    kondisi_per_blok: int = 8,
) -> np.ndarray:
    """Mengembalikan mask boolean untuk kondisi yang aman di dalam blok partisipan.

    Pada sesi 16 Nov 2026 terdapat pergeseran sistematis ~28 detik sehingga kondisi ke-8
    (indeks lokal 7 dalam blok 0..7) jatuh pada jeda ganti partisipan atau terpotong (#64).
    """
    no_arr = np.asarray(no_kondisi, dtype=np.int64)
    posisi_lokal = (no_arr - 1) % kondisi_per_blok
    return posisi_lokal <= posisi_maks_dalam_blok


def buat_jendela_geser(
    X: np.ndarray,
    panjang_jendela: int = 40,
    langkah: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Membuat jendela bergeser sepanjang urutan waktu.

    Args:
        X: Tensor sekuens berukuran [N, T, D]
        panjang_jendela: Panjang frame per jendela (default: 40 frame = 4,0 detik @ 10 fps)
        langkah: Lompatan frame antarjendela (default: 20 frame = 2,0 detik @ 10 fps)

    Returns:
        X_jendela: [N_total, panjang_jendela, D]
        indeks_asal: Indeks sampel asal [N_total]
    """
    N, T, _ = X.shape
    if T < panjang_jendela:
        raise ValueError(f"Panjang sekuens {T} lebih pendek dari panjang jendela {panjang_jendela}")
    if langkah <= 0:
        raise ValueError("Parameter langkah harus lebih besar dari 0")

    jendela_list = []
    indeks_list = []
    for i in range(N):
        for start in range(0, T - panjang_jendela + 1, langkah):
            jendela_list.append(X[i, start : start + panjang_jendela, :])
            indeks_list.append(i)

    return np.array(jendela_list, dtype=X.dtype), np.array(indeks_list, dtype=np.int64)


def split_partisipan(
    X: np.ndarray,
    y: np.ndarray,
    partisipan: np.ndarray,
    latih_ids: list[str] | tuple[str, ...] | None = None,
    val_ids: list[str] | tuple[str, ...] | None = None,
    uji_ids: list[str] | tuple[str, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Membagi data berdasarkan ID partisipan secara independen (mencegah data leakage)."""
    if latih_ids is None:
        latih_ids = ("P01", "P02", "P03", "P04")
    if val_ids is None:
        val_ids = ("P05", "P06")
    if uji_ids is None:
        uji_ids = ("P07", "P08")

    p_arr = np.asarray(partisipan)
    mask_tr = np.isin(p_arr, list(latih_ids))
    mask_va = np.isin(p_arr, list(val_ids))
    mask_te = np.isin(p_arr, list(uji_ids))

    return (
        X[mask_tr], y[mask_tr],
        X[mask_va], y[mask_va],
        X[mask_te], y[mask_te],
    )


if __name__ == "__main__":
    print("Menguji pemotong_jendela.py...")
    X_sim = np.random.randn(56, 180, 36).astype(np.float32)
    X_win, idx_asal = buat_jendela_geser(X_sim, panjang_jendela=40, langkah=20)
    print("X_sim shape:", X_sim.shape, "-> X_win shape:", X_win.shape)
    assert X_win.shape == (56 * 8, 40, 36), "Ukuran jendela geser tidak sesuai!"
    print("OK: pengujian pemotong_jendela.py lulus.")
