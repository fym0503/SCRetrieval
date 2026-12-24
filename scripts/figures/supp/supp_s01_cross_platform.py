#!/usr/bin/env python3
"""Reproduce Supplementary Figure S1: Cross-Platform 21-Metric Heatmap (PBMC-Ding, Pancreas)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR
from supp._supp_common import plot_21metric_scenario


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S1.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s01_s03_all21_metrics_postfix.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s1_all_metrics.pdf")
    args = p.parse_args()
    print("Saved", plot_21metric_scenario(pd.read_csv(args.input), "1", "Cross-Platform (PBMC-Ding, Pancreas)", ["PBMC-Ding", "Pancreas"], args.out))


if __name__ == "__main__":
    main()
