"""Pengujian modul pemotong jendela dan segmentasi sekuens Tim 7."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

from src.protokol import pemotong_jendela as pj  # noqa: E402


class TestPemotongJendela(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        self.X = rng.normal(size=(4, 40, 3)).astype(np.float32)
        self.y = np.arange(4, dtype=np.float32)
        self.partisipan = np.array(["P01", "P06", "P07", "P08"])

    def test_potong_detik_awal(self) -> None:
        hasil = pj.potong_detik_awal(self.X, detik_awal=1.0, fps=10)
        self.assertEqual(hasil.shape, (4, 30, 3))
        np.testing.assert_array_equal(hasil, self.X[:, 10:, :])

    def test_potong_detik_awal_invalid(self) -> None:
        with self.assertRaises(ValueError):
            pj.potong_detik_awal(self.X[:, :5, :], detik_awal=1.0, fps=10)

    def test_jendela_geser(self) -> None:
        X_win, idx = pj.buat_jendela_geser(self.X, panjang_jendela=20, langkah=10)
        self.assertEqual(X_win.shape, (12, 20, 3))
        np.testing.assert_array_equal(idx, np.repeat(np.arange(4), 3))
        np.testing.assert_array_equal(X_win[0], self.X[0, :20, :])
        np.testing.assert_array_equal(X_win[3], self.X[1, :20, :])

    def test_jendela_terlalu_panjang(self) -> None:
        with self.assertRaises(ValueError):
            pj.buat_jendela_geser(self.X, panjang_jendela=50, langkah=25)

    def test_split_partisipan(self) -> None:
        Xtr, ytr, Xva, yva, Xte, yte = pj.split_partisipan(
            self.X, self.y, self.partisipan
        )
        self.assertEqual(Xtr.shape[0], 1)
        self.assertEqual(Xva.shape[0], 1)
        self.assertEqual(Xte.shape[0], 2)
        np.testing.assert_array_equal(ytr, [0.0])
        np.testing.assert_array_equal(yva, [1.0])
        np.testing.assert_array_equal(yte, [2.0, 3.0])

    def test_split_partisipan_kosong(self) -> None:
        Xtr, *_ = pj.split_partisipan(
            self.X, self.y, self.partisipan,
            latih_ids=["P99"], val_ids=["P06"], uji_ids=["P07", "P08"],
        )
        self.assertEqual(Xtr.shape[0], 0)

    def test_pilih_kondisi_dalam_blok(self) -> None:
        no = np.arange(1, 65, dtype=np.int64)
        mask = pj.pilih_kondisi_dalam_blok(no, posisi_maks_dalam_blok=6, kondisi_per_blok=8)
        self.assertEqual(int(mask.sum()), 56)
        # Kondisi kelipatan 8 (#8, #16, ..., #64) harus terbuang
        self.assertFalse(mask[7])
        self.assertFalse(mask[63])
        self.assertTrue(mask[0])
        self.assertTrue(mask[6])


if __name__ == "__main__":
    unittest.main()
