"""Pengujian unit Sprint 2 (#25): sakelar A0/A1, LOPO non-uji, uji mutu geser, dan hitung repetisi."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data, mutu  # noqa: E402
from src.tim import hitung_repetisi as hr  # noqa: E402


class TestProtokolSprint2(unittest.TestCase):
    def test_sakelar_a0_vs_a1_dan_hash_tetap(self) -> None:
        h_sebelum = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
        Xtr1, ytr1, Xva1, yva1, _, _, m1 = data.muat_dengan_meta(koreksi=True)
        Xtr0, ytr0, Xva0, yva0, _, _, m0 = data.muat_dengan_meta(koreksi=False)
        h_sesudah = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())

        self.assertEqual(h_sebelum, h_sesudah)
        self.assertTrue(m1["koreksi"])
        self.assertFalse(m0["koreksi"])
        self.assertEqual(Xtr1.shape, (224, 40, 36))
        self.assertEqual(Xva1.shape, (112, 40, 36))
        # A0 menyertakan ekor blok sehingga jumlah klip non-uji lebih besar
        self.assertGreater(len(Xtr0) + len(Xva0), len(Xtr1) + len(Xva1))
        # Bebas kebocoran partisipan pada A0 maupun A1
        self.assertTrue(set(m0["partisipan_train"]).isdisjoint(set(m0["partisipan_val"])))
        self.assertTrue(set(m0["partisipan_train"]).isdisjoint(set(m0["partisipan_test"])))
        self.assertTrue(set(m0["partisipan_val"]).isdisjoint(set(m0["partisipan_test"])))

        # Verifikasi sakelar via variabel lingkungan
        os.environ["PROTOKOL_TANPA_KOREKSI"] = "1"
        try:
            *_, m_env = data.muat_dengan_meta()
            self.assertFalse(m_env["koreksi"])
        finally:
            os.environ.pop("PROTOKOL_TANPA_KOREKSI", None)

    def test_lopo_non_uji_bebas_holdout(self) -> None:
        for p in data.PARTISIPAN_NON_UJI:
            Xtr, ytr, Xva, yva = data.muat_lopo_non_uji(p)
            self.assertEqual(len(Xva), 56)       # 7 kondisi x 8 klip
            self.assertEqual(len(Xtr), 280)      # 5 partisipan x 56 klip
            self.assertEqual(len(ytr), 280)
            self.assertEqual(len(yva), 56)
            self.assertAlmostEqual(float(Xtr.mean()), 0.0, places=3)

        for p_uji in data.PARTISIPAN_UJI:
            with self.assertRaises(ValueError):
                data.muat_lopo_non_uji(p_uji)

    def test_uji_geser_mutu_independen(self) -> None:
        _, lulus = mutu.bangun_laporan_mutu()
        self.assertTrue(lulus)

    def test_hitung_repetisi_r0_dan_r1_pada_sinyal_sintetis(self) -> None:
        *_, meta = data.muat_dengan_meta(koreksi=True)
        nama_fitur = tuple(meta["nama_fitur"])
        idx = {n: i for i, n in enumerate(nama_fitur)}

        # Buat sinyal sinus 6 puncak untuk putar bahu (-siku_dy) pada 180 frame
        t = np.arange(180, dtype=np.float32) * 0.1
        X_bahu = np.zeros((180, 36), dtype=np.float32)
        gel = -0.5 * np.sin(2.0 * np.pi * (6.0 / 18.0) * t)
        X_bahu[:, idx["siku_L_dy"]] = gel
        X_bahu[:, idx["siku_R_dy"]] = gel
        r1_bahu = hr.hitung_repetisi_r1(X_bahu, nama_fitur, "putar bahu")
        self.assertGreaterEqual(r1_bahu["jumlah"], 5)
        self.assertLessEqual(r1_bahu["jumlah"], 7)

        # Buat sinyal tahanan statis (angkat lengan di atas bahu) -> 1 tahanan, bukan 10
        X_tahan = np.zeros((180, 36), dtype=np.float32)
        X_tahan[:, idx["pergelangan_L_dy"]] = -0.8
        X_tahan[:, idx["pergelangan_R_dy"]] = -0.8
        r1_tahan = hr.hitung_repetisi_r1(X_tahan, nama_fitur, "angkat kedua lengan")
        self.assertEqual(r1_tahan["jumlah"], 1)

    def test_purwarupa_bmin_onnx_valid(self) -> None:
        from purwarupa.inferensi import PurwarupaBMin

        mesin = PurwarupaBMin()
        with np.load(AKAR / "data" / "pose_sesi_16nov.npz", allow_pickle=True) as d:
            idx3 = int(np.where(d["no"] == 3)[0][0])
            X_180 = d["X_fitur_36"][idx3, data.IDX_AWAL_JENDELA : data.IDX_AKHIR_JENDELA, :]
        res = mesin.prediksi_sekuens(X_180)
        self.assertEqual(res["prediksi_kelas"], "putar leher pelan")
        self.assertEqual(res["hitungan_repetisi"], 6)


if __name__ == "__main__":
    unittest.main()
