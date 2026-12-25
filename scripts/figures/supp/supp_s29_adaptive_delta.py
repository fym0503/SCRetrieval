#!/usr/bin/env python3
"""Reproduce Supplementary Figure S29: Percentage-point changes (Adaptive - Fixed 10%) across 12 models."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

MODEL_ORDER = [
    "PCA", "scVI", "LDVAE", "CellBlast", "CellPLM", "Geneformer",
    "scGPT", "SCimilarity", "scMuLan", "UCE", "scFoundation", "CellFishing.jl",
]
DATASETS = [("PBMC", "a  PBMC"), ("Pancreas", "b  Pancreas"), ("COVID", "c  COVID"), ("Ionocyte", "d  Ionocyte")]
METRICS = [
    ("precision", "Δ Precision (pp)", (-16.0, 16.0), [-15, 0, 15]),
    ("recall", "Δ Recall (pp)", (-95.0, 95.0), [-90, 0, 90]),
    ("f1", "Δ F1 (pp)", (-16.0, 16.0), [-15, 0, 15]),
]


def plot_s29(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.2)
    fig, axes = plt.subplots(4, 3, figsize=(9.6, 9.6), dpi=300, sharey="row")
    y_pos = np.arange(len(MODEL_ORDER), dtype=float)

    for r, (ds, label) in enumerate(DATASETS):
        sub = df[df["dataset"] == ds].set_index("model")
        for c, (mcol, xlabel, xlim, xticks) in enumerate(METRICS):
            ax = axes[r, c]
            vals = [float(sub.loc[m, mcol]) for m in MODEL_ORDER]
            colors = ["#D97724" if v >= 0 else "#2B6CB0" for v in vals]
            ax.barh(y_pos, vals, height=0.68, color=colors, edgecolor="#1F2933", lw=0.35)
            ax.axvline(0.0, color="#111111", lw=0.8)
            for yi, v in zip(y_pos, vals):
                pad = (xlim[1] - xlim[0]) * 0.018
                if v >= 0:
                    ax.text(v + pad, yi, f"+{v:.1f}", va="center", ha="left", fontsize=5.8, color="#1F2933")
                else:
                    ax.text(v - pad, yi, f"{v:.1f}", va="center", ha="right", fontsize=5.8, color="#1F2933")
            ax.set_xlim(*xlim)
            ax.set_xticks(xticks)
            ax.set_xlabel(xlabel, fontsize=7.0)
            ax.grid(axis="x", ls=":", alpha=0.30)
            if c == 0:
                ax.set_yticks(y_pos)
                ax.set_yticklabels(MODEL_ORDER, fontsize=6.8)
                ax.invert_yaxis()
                ax.text(-0.34, 1.05, label, transform=ax.transAxes, fontsize=8.4, fontweight="bold", va="bottom", ha="left")

    handles = [
        Patch(fc="#2B6CB0", ec="#1F2933", lw=0.4, label="Fixed ratio higher"),
        Patch(fc="#D97724", ec="#1F2933", lw=0.4, label="Adaptive higher"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.955), ncol=2, frameon=False, fontsize=7.8)
    fig.suptitle("Supplementary Figure 29: Changes in Novel-Cell Detection Under Local-Window Adaptive Thresholding", fontsize=9.8, fontweight="bold", y=0.988)
    fig.subplots_adjust(left=0.14, right=0.975, top=0.91, bottom=0.05, wspace=0.22, hspace=0.42)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S29 (adaptive vs. fixed-10% delta pp).")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s29_adaptive_delta_pp.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s29_adaptive_delta.pdf")
    args = p.parse_args()
    print("Saved", plot_s29(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
