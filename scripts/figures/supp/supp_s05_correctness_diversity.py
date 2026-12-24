#!/usr/bin/env python3
"""Reproduce Supplementary Figure S5: Correctness vs. Batch Diversity (PBMC, Pancreas, Tabula, Muscle)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR
from supp._supp_common import plot_correctness_diversity_group


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S5.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s01_s03_all21_metrics_postfix.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s5_correctness_diversity.pdf")
    args = p.parse_args()
    print("Saved", plot_correctness_diversity_group(pd.read_csv(args.input), "5", "PBMC-Ding, Pancreas, Tabula, Muscle-Aging", ["PBMC-Ding", "Pancreas", "Tabula", "Muscle-Aging"], args.out))


if __name__ == "__main__":
    main()
