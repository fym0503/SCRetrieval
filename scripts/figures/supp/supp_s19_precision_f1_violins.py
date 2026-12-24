#!/usr/bin/env python3
"""Reproduce Supplementary Figure S19 (Violins): PBMC marker Precision & F1 violins across K = 100..300."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure
from supp._supp_common import draw_ranked_violins


def plot_s19_violins(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.0)
    ks = [100, 150, 200, 250, 300]
    letters = [("a", "b"), ("d", "e"), ("g", "h"), ("j", "k"), ("m", "n")]
    ymax_p = max(0.22, float(df["precision"].max()) * 1.08)
    ymax_f = max(0.16, float(df["f1"].max()) * 1.08)
    fig, axes = plt.subplots(5, 2, figsize=(9.4, 12.6), dpi=300)

    for r, K in enumerate(ks):
        sub = df[df["k_genes"] == K]
        draw_ranked_violins(axes[r, 0], sub, "precision", "Precision", (-0.004, ymax_p), letters[r][0], f"K = {K}")
        draw_ranked_violins(axes[r, 1], sub, "f1", "F1 score", (-0.004, ymax_f), letters[r][1], f"K = {K}")

    fig.suptitle("Supplementary Figure 19 (a,b,d,e,g,h,j,k,m,n): PBMC Marker Precision & F1 Across K = 100–300", fontsize=9.8, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.945, bottom=0.06, wspace=0.22, hspace=0.58)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S19 Precision & F1 violins.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s18_s19_pbmc_topk_metrics.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s19_precision_f1_violins.pdf")
    args = p.parse_args()
    print("Saved", plot_s19_violins(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
