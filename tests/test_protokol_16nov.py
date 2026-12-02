"""Pengujian integritas protokol data primer asli 16 November 2026 — Tim 7."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402


class TestProtokolData16Nov(unittest.TestCase):
    def test_jenis_tugas_dan_dimensi(self) -> None:
        self.assertEqual(data.TUGAS, "klasifikasi")
        Xtr, ytr, Xva, yva, Xte, yte, meta = data.muat_dengan_meta()
        self.assertEqual(Xtr.shape, (224, 40, 36))
        self.assertEqual(Xva.shape, (112, 40, 36))
        self.assertEqual(Xte.shape, (112, 40, 36))
        self.assertEqual(len(ytr), 224)
        self.assertEqual(len(yva), 112)
        self.assertEqual(len(yte), 112)
        # Pastikan cukup untuk batch=128 pada src.common.baseline
        self.assertGreaterEqual(len(Xtr), 128)
        self.assertEqual(meta["n_kondisi_pakai"], 56)
        self.assertGreaterEqual(meta["deteksi_min_pakai"], 99.9)

    def test_bebas_kebocoran_partisipan(self) -> None:
        *_, meta = data.muat_dengan_meta()
        s_tr = set(meta["partisipan_train"].tolist())
        s_va = set(meta["partisipan_val"].tolist())
        s_te = set(meta["partisipan_test"].tolist())
        self.assertEqual(s_tr, {"P01", "P02", "P03", "P04"})
        self.assertEqual(s_va, {"P05", "P06"})
        self.assertEqual(s_te, {"P07", "P08"})
        self.assertTrue(s_tr.isdisjoint(s_va))
        self.assertTrue(s_tr.isdisjoint(s_te))
        self.assertTrue(s_va.isdisjoint(s_te))

    def test_bebas_nan_dan_semua_kelas_hadir(self) -> None:
        Xtr, ytr, Xva, yva, Xte, yte = data.muat()
        for arr in (Xtr, Xva, Xte):
            self.assertTrue(np.isfinite(arr).all())
        for y in (ytr, yva, yte):
            self.assertEqual(set(np.unique(y).tolist()), {0, 1, 2, 3})

    def test_normalisasi_dari_latih_saja(self) -> None:
        Xtr, _, Xva, _, _, _ = data.muat()
        self.assertAlmostEqual(float(Xtr.mean()), 0.0, places=3)
        self.assertAlmostEqual(float(Xtr.std()), 1.0, places=2)
        # Validasi memakai statistik latih, bukan dinormalisasi terpisah
        self.assertNotAlmostEqual(float(Xva.mean()), 0.0, places=4)

    def test_data_hash_konsisten(self) -> None:
        h1 = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
        h2 = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
        self.assertEqual(len(h1), 32)
        self.assertEqual(h1, h2)


if __name__ == "__main__":
    unittest.main()
