"""Unit tests for configurable adaptive local-window novel cell-state detection."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ADAPTIVE_DIR = ROOT / "downstream_analysis" / "novel_celltype_detection"
sys.path.insert(0, str(ADAPTIVE_DIR))

from adaptive_threshold import adaptive_novel_threshold, resolve_window_size


class AdaptiveThresholdTests(unittest.TestCase):
    def test_resolve_window_size_defaults_and_overrides(self):
        # Default 5% window on 1,000 cells -> 50
        self.assertEqual(resolve_window_size(1000), 50)
        # Rare 0.1% population on 10,000 cells -> 10
        self.assertEqual(resolve_window_size(10000, window_fraction=0.001), 10)
        # Clamped to min_window when fraction yields fewer than 5 cells
        self.assertEqual(resolve_window_size(1000, window_fraction=0.001, min_window=5), 5)
        # Explicit integer window_size overrides window_fraction
        self.assertEqual(resolve_window_size(10000, window_fraction=0.05, window_size=12), 12)
        # Clamped to n_cells // 2 when window_size is overly large
        self.assertEqual(resolve_window_size(20, window_size=15, min_window=5), 10)
        # Invalid inputs raise ValueError
        with self.assertRaises(ValueError):
            resolve_window_size(8, min_window=5)
        with self.assertRaises(ValueError):
            resolve_window_size(100, window_fraction=0.5)

    def test_adaptive_threshold_detects_clear_novel_tail(self):
        rng = np.random.default_rng(7)
        existing = rng.normal(loc=0.90, scale=0.01, size=950)
        novel = rng.normal(loc=0.45, scale=0.01, size=50)
        scores = np.concatenate([existing, novel])
        res = adaptive_novel_threshold(scores, window_fraction=0.05)
        self.assertEqual(res["window_size"], 50)
        self.assertEqual(res["predicted_novel_count"], 50)
        self.assertTrue(np.all(res["is_novel"][950:]))
        self.assertFalse(np.any(res["is_novel"][:950]))
        self.assertGreater(res["max_drop"], 0.40)

    def test_ultra_rare_population_recovered_with_small_window(self):
        rng = np.random.default_rng(42)
        existing = np.linspace(0.95, 0.70, 9990)
        novel = rng.normal(loc=0.35, scale=0.005, size=10)  # 0.1% ultra-rare population
        scores = np.concatenate([existing, novel])
        res_rare = adaptive_novel_threshold(scores, window_size=10, min_window=5)
        self.assertEqual(res_rare["window_size"], 10)
        self.assertEqual(res_rare["predicted_novel_count"], 10)
        self.assertTrue(np.all(res_rare["is_novel"][9990:]))

    def test_constant_scores_return_no_novel_cells(self):
        scores = np.ones(100, dtype=float) * 0.8
        res = adaptive_novel_threshold(scores)
        self.assertEqual(res["max_drop"], 0.0)
        self.assertEqual(res["predicted_novel_count"], 0)
        self.assertEqual(res["threshold"], float("-inf"))

    def test_cli_window_fraction_and_window_size_flags(self):
        script = ADAPTIVE_DIR / "adaptive_threshold.py"
        with tempfile.TemporaryDirectory() as tmpdir:
            in_csv = Path(tmpdir) / "scores.csv"
            out_csv = Path(tmpdir) / "pred.csv"
            scores = np.concatenate([np.full(190, 0.92), np.full(10, 0.40)])
            pd.DataFrame({"cell_id": np.arange(200), "top1_similarity": scores}).to_csv(in_csv, index=False)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--input_csv",
                    str(in_csv),
                    "--window_size",
                    "10",
                    "--output_csv",
                    str(out_csv),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("w=10", proc.stdout)
            self.assertIn("novel=10", proc.stdout)
            pred = pd.read_csv(out_csv)
            self.assertEqual(int(pred["is_novel_adaptive"].sum()), 10)


if __name__ == "__main__":
    unittest.main()
