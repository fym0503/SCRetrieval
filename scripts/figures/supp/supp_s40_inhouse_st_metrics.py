#!/usr/bin/env python3
"""Reproduce Supplementary Figure S40: In-House AD Spatial Transcriptomics Full Metrics (Post-Fix)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR
from supp._supp_common import plot_inhouse_ad_modality


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S40.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s40_inhouse_st_full_metrics.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s40_inhouse_st_metrics.pdf")
    args = p.parse_args()
    print("Saved", plot_inhouse_ad_modality(args.input, "40", "Spatial Transcriptomics (ST)", args.out))


if __name__ == "__main__":
    main()
