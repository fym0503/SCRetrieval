#!/usr/bin/env python3
"""Reproduce Supplementary Figure S27: Fixed similarity-percentile threshold sensitivity (5%-30%)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

MODEL_ORDER = [
    "PCA", "scVI", "LDVAE", "CellBlast", "CellPLM", "Geneformer",
    "scGPT", "SCimilarity", "scMuLan", "UCE", "scFoundation", "CellFishing.jl",
]
MODEL_COLORS = {
    "PCA": "#E47A7A",
    "scVI": "#D4884A",
    "LDVAE": "#9E9B45",
    "CellBlast": "#7BA852",
    "CellPLM": "#45A56B",
    "Geneformer": "#3AA69A",
    "scGPT": "#3BA6C4",
    "SCimilarity": "#4D8CD9",
    "scMuLan": "#7D7FD9",
    "UCE": "#A372D9",
    "scFoundation": "#CC6AC4",
    "CellFishing.jl": "#DF6B9B",
}
DATASETS = ["COVID", "Pancreas", "PBMC", "Ionocyte"]
METRICS = [("f1", "F1 score"), ("recall", "Recall"), ("precision", "Precision")]


def plot_s27(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.4)
    fig, axes = plt.subplots(4, 3, figsize=(9.6, 8.6), dpi=300)

    for r, ds in enumerate(DATASETS):
        sub_ds = df[df["dataset"] == ds]
        for c, (mcol, mlabel) in enumerate(METRICS):
            ax = axes[r, c]
            for m in MODEL_ORDER:
                sm = sub_ds[sub_ds["model"] == m].sort_values("threshold")
                if sm.empty:
                    continue
                ax.plot(
                    sm["threshold"].to_numpy(float),
                    sm[mcol].to_numpy(float),
                    color=MODEL_COLORS[m],
                    marker="o",
                    ms=2.8,
                    lw=1.1,
                    label=m,
                    alpha=0.9,
                )
            ax.set_xticks([5, 10, 15, 20, 25, 30])
            ax.set_xticklabels(["5.0", "10.0", "15.0", "20.0", "25.0", "30.0"], fontsize=6.4)
            ax.set_xlabel("Threshold (%)", fontsize=6.8)
            ax.grid(axis="y", ls=":", alpha=0.35)
            if r == 0:
                ax.set_title(mlabel, fontsize=8.4, fontweight="bold", pad=5)
            if c == 0:
                ax.set_ylabel(ds, fontsize=8.4, fontweight="bold")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", bbox_to_anchor=(0.995, 0.52), ncol=1, frameon=True, framealpha=0.95, fontsize=7.0)
    fig.suptitle("Supplementary Figure 27: Novel-Cell Detection Metrics Across Fixed Similarity Thresholds (5%–30%)", fontsize=9.8, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.075, right=0.845, top=0.925, bottom=0.06, wspace=0.26, hspace=0.40)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S27 (fixed threshold sensitivity).")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s27_novel_fixed_ratios.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s27_novel_fixed_ratios.pdf")
    args = p.parse_args()
    print("Saved", plot_s27(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
