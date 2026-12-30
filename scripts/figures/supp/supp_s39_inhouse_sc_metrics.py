#!/usr/bin/env python3
"""Reproduce Supplementary Figure S39 (R2 Supplementary Fig. 42): In-House AD snRNA-seq Full Metrics (Post-Fix)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR
from supp._supp_common import plot_inhouse_ad_modality


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S39.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s39_inhouse_sc_full_metrics.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s39_inhouse_sc_metrics.pdf")
    args = p.parse_args()
    print("Saved", plot_inhouse_ad_modality(args.input, "39", "snRNA-seq", args.out))


if __name__ == "__main__":
    main()
