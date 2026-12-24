#!/usr/bin/env python3
"""Reproduce Supplementary Figure S13: Retrieval Depth K Sensitivity on Cerebellum-dev (R2 Post-Fix)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR
from supp._supp_common import plot_k_sensitivity_dataset


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S13.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s11_s13_k_sensitivity_postfix.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s13_cerebellum_k_sensitivity.pdf")
    args = p.parse_args()
    print("Saved", plot_k_sensitivity_dataset(pd.read_csv(args.input), "13", "Cerebellum-dev", args.out))


if __name__ == "__main__":
    main()
