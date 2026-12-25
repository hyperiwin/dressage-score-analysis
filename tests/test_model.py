"""Portable regression checks for core numerical calculations.

Run from repository root: python -m unittest discover -s tests -v
"""
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dressage_model import run_analysis, DEFAULT_MANUAL_PMFS
from dressage_plots import plot_sweep, plot_distributions, plot_training_offsets

BOOK = ROOT / "data" / "Dressage_Tests.xlsx"


class ModelTests(unittest.TestCase):
    def test_beta_prix_st_georges(self):
        result = run_analysis(test="FEI Prix St Georges", book=BOOK, grid_step=.2)
        self.assertAlmostEqual(result["settings"]["B"], .9375)
        self.assertEqual(result["settings"]["movements"], 26)
        self.assertTrue(all(result["results"].loc[result["results"].matched, "mean_pct"].between(0,100)))
        detail = result["detail"]
        if detail.matched.sum() == 3:
            self.assertLess(detail.mean_pct.max()-detail.mean_pct.min(), 1e-7)
        for frame_name in ("neutral", "curves"):
            for col in result[frame_name].columns[1:]:
                self.assertAlmostEqual(float(result[frame_name][col].sum()),1.0, places=9)
        for plot_func in (plot_sweep, plot_distributions, plot_training_offsets):
            self.assertTrue(plot_func(result).startswith(b"\x89PNG\r\n\x1a\n"))

    def test_beta_training_and_grand_prix(self):
        for name in ("USEF Training 1", "FEI Grand Prix"):
            with self.subTest(name=name):
                result = run_analysis(test=name, book=BOOK, grid_step=.4)
                self.assertTrue(result["settings"]["B"] >= 0.)
                self.assertTrue(result["settings"]["B"] <= 1.)
                self.assertFalse(result["results"].empty)

    def test_across_test_parity(self):
        for name in ("USEF Training 1", "USEF Third 3", "FEI Grand Prix"):
            with self.subTest(name=name):
                p = run_analysis(test=name,book=BOOK,parity_only=True)
                self.assertGreaterEqual(p["B"],0.)
                self.assertAlmostEqual(p["gap_7"], p["B"] * .5, delta=.04)

    def test_manual_model_and_invalid_column(self):
        result = run_analysis(test="USEF First 1",book=BOOK,model="Manual PMFs",grid_step=.4)
        self.assertFalse(result["results"].empty)
        bad = {k:list(v) for k,v in DEFAULT_MANUAL_PMFS.items()}
        bad["p6"][0] += .05
        with self.assertRaises(ValueError):
            run_analysis(test="USEF First 1",book=BOOK,model="Manual PMFs",grid_step=.4,manual_pmfs=bad)


if __name__ == "__main__":
    unittest.main()
