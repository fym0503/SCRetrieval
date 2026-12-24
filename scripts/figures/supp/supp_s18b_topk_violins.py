#!/usr/bin/env python3
"""Reproduce Supplementary Figure S18b: Ranked PBMC Top-K marker recall violins at K = 150..300."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure
from supp._supp_common import draw_ranked_violins


def plot_s18b(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.4)
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.4), dpi=300)
    ymax_r = float(df["recall"].max()) * 1.10
    for ax, K in zip(axes.flat, [150, 200, 250, 300]):
        draw_ranked_violins(ax, df[df["k_genes"] == K], "recall", "Marker Recall", (-0.005, ymax_r), "", f"K = {K}")
    fig.suptitle("Supplementary Figure 18b: Comparative Method Ranking by Top-K Recall (9 PBMC Platforms)", fontsize=9.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.90, bottom=0.14, wspace=0.22, hspace=0.52)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S18b.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s18_s19_pbmc_topk_metrics.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s18b_topk_violins.pdf")
    args = p.parse_args()
    print("Saved", plot_s18b(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
