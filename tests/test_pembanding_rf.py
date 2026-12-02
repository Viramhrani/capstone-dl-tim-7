"""Pengujian unit untuk pembanding non-DL (Ringkasan Fitur Biomekanik + Random Forest)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

from src.pembanding import fitur_sendi_rf as rf  # noqa: E402


class TestPembandingRF(unittest.TestCase):
    def test_ringkas_fitur_bentuk_dan_hingga(self) -> None:
        rng = np.random.default_rng(7)
        X = rng.normal(size=(12, 40, 36)).astype(np.float32)
        F = rf.ringkas_fitur_klip(X)
        self.assertEqual(F.shape, (12, 180))
        self.assertTrue(np.all(np.isfinite(F)))

    def test_ringkas_fitur_tolak_dimensi_salah(self) -> None:
        with self.assertRaises(ValueError):
            rf.ringkas_fitur_klip(np.zeros((40, 36), dtype=np.float32))
        with self.assertRaises(ValueError):
            rf.ringkas_fitur_klip(np.zeros((2, 1, 36), dtype=np.float32))

    def test_bedakan_sinyal_statis_dan_berosilasi(self) -> None:
        t = np.linspace(0.0, 2 * np.pi * 3, 40, dtype=np.float32)
        statis = np.zeros((1, 40, 36), dtype=np.float32)
        osilasi = np.tile(np.sin(t)[None, :, None], (1, 1, 36)).astype(np.float32)
        f_statis = rf.ringkas_fitur_klip(statis)
        f_osilasi = rf.ringkas_fitur_klip(osilasi)
        # std (indeks 36..71) dan abs_diff_mean (108..143) harus lebih besar pada sinyal osilasi
        self.assertGreater(float(f_osilasi[0, 36:72].mean()), float(f_statis[0, 36:72].mean()) + 0.5)
        self.assertGreater(float(f_osilasi[0, 108:144].mean()), float(f_statis[0, 108:144].mean()) + 0.1)

    def test_latih_rf_deterministik_dan_akurat_pada_simulasi(self) -> None:
        rng = np.random.default_rng(42)
        X_list, y_list = [], []
        for k in range(4):
            pusat = np.zeros((1, 40, 36), dtype=np.float32)
            pusat[:, :, k * 8 : (k + 1) * 8] = 2.5
            sampel = pusat + 0.3 * rng.normal(size=(16, 40, 36)).astype(np.float32)
            X_list.append(sampel)
            y_list.append(np.full(16, k, dtype=np.int64))
        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)

        clf1 = rf.latih_rf(X, y, seed=1, n_estimators=50)
        clf2 = rf.latih_rf(X, y, seed=1, n_estimators=50)
        p1 = clf1.predict(rf.ringkas_fitur_klip(X))
        p2 = clf2.predict(rf.ringkas_fitur_klip(X))
        np.testing.assert_array_equal(p1, p2)
        self.assertGreaterEqual(float((p1 == y).mean()), 0.95)


if __name__ == "__main__":
    unittest.main()
