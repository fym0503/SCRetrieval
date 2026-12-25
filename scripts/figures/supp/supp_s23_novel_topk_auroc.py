#!/usr/bin/env python3
"""Reproduce Supplementary Figure S23: Top-K (K = 1..30) AUROC sensitivity for novel cell state detection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

MODEL_ORDER = [
    "PCA", "scVI", "LDVAE", "CellBlast", "CellPLM", "Geneformer",
    "scGPT", "SCimilarity", "scMuLan", "UCE", "scFoundation", "CellFishing.jl",
]
MODEL_COLORS = {
    "PCA": "#D62728",
    "scVI": "#FF7F0E",
    "LDVAE": "#2CA02C",
    "CellBlast": "#1F3B73",
    "CellPLM": "#E377C2",
    "Geneformer": "#6BAED6",
    "scGPT": "#C51B8A",
    "SCimilarity": "#637939",
    "scMuLan": "#31A354",
    "UCE": "#7F7F7F",
    "scFoundation": "#111111",
    "CellFishing.jl": "#D9C382",
}
DATASETS = [
    ("PBMC", "PBMC-Ding Dataset", (0.50, 0.91)),
    ("Pancreas", "Pancreas Dataset", (0.10, 0.88)),
    ("Ionocyte", "Ionocyte Dataset", (0.00, 1.01)),
    ("COVID", "COVID Dataset", (0.30, 0.81)),
]


def plot_s23(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.8)
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 6.2), dpi=300)

    for idx, (ax, (ds, title, ylim)) in enumerate(zip(axes.flat, DATASETS)):
        sub = df[df["dataset"] == ds]
        for m in MODEL_ORDER:
            sm = sub[sub["model"] == m].sort_values("k")
            if sm.empty:
                continue
            ax.plot(
                sm["k"].to_numpy(float),
                sm["mean_auroc"].to_numpy(float),
                color=MODEL_COLORS[m],
                lw=1.35,
                label=m,
                alpha=0.92,
            )
        ax.set_title(title, fontsize=8.8, fontweight="bold", pad=5)
        ax.set_xlabel("K", fontsize=7.8)
        ax.set_ylabel("AUROC", fontsize=7.8)
        ax.set_xlim(0.5, 30.8)
        ax.set_xticks([1, 5, 10, 20, 30])
        ax.set_ylim(*ylim)
        ax.grid(axis="y", ls=":", alpha=0.35)
        ax.text(-0.14, 1.05, chr(ord("a") + idx), transform=ax.transAxes, fontsize=9.4, fontweight="bold", va="bottom")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.52, 0.01), ncol=6, frameon=False, fontsize=7.2)
    fig.suptitle("Supplementary Figure 23: Hyperparameter Sensitivity of K for Novel Cell State Detection", fontsize=9.8, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.90, bottom=0.14, wspace=0.24, hspace=0.38)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S23 (Top-K AUROC sensitivity).")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s23_novel_topk_auroc.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s23_novel_topk_auroc.pdf")
    args = p.parse_args()
    print("Saved", plot_s23(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
