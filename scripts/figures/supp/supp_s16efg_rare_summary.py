#!/usr/bin/env python3
"""Reproduce Supplementary Figure S16e-g: 12-model rare-type Recall, Precision, and F1 (Fixed vs. Adaptive)."""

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

MODEL_ORDER_12 = [
    "CellPLM", "scMuLan", "Geneformer", "scGPT", "SCimilarity", "UCE",
    "scFoundation", "scVI", "LDVAE", "PCA", "CellBlast", "CellFishing.jl",
]


def plot_s16efg(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.4), dpi=300, sharey=True)
    models = [m for m in MODEL_ORDER_12 if m in df["method"].unique()]
    y_m, bh = np.arange(len(models), dtype=float), 0.36
    fix_df = df[df["mode"] == "Fixed Top50"].set_index("method")
    adp_df = df[df["mode"] == "Adaptive"].set_index("method")

    for ax, (mcol, mlabel, pid) in zip(axes, [("recall", "Marker recall", "e"), ("precision", "Marker precision", "f"), ("f1", "Marker F1", "g")]):
        ax.barh(y_m + bh / 2, [float(fix_df.loc[m, mcol]) for m in models], height=bh, color="#94A3B8", ec="#1F2933", lw=0.35)
        ax.barh(y_m - bh / 2, [float(adp_df.loc[m, mcol]) for m in models], height=bh, color="#2B5B84", ec="#1F2933", lw=0.35)
        ax.set_xlabel(mlabel, fontsize=7.6)
        ax.set_title(f"Rare types — {mlabel}", fontsize=8.2, fontweight="bold", loc="left", pad=5)
        ax.text(-0.08, 1.04, pid, transform=ax.transAxes, fontsize=9.4, fontweight="bold", va="bottom", ha="left")
        ax.grid(axis="x", ls=":", alpha=0.35)

    axes[0].set_yticks(y_m); axes[0].set_yticklabels(models, fontsize=7.2); axes[0].invert_yaxis()
    fig.legend(
        handles=[Patch(fc="#94A3B8", ec="#1F2933", lw=0.4, label="Fixed Top50"), Patch(fc="#2B5B84", ec="#1F2933", lw=0.4, label="Adaptive (w = 10)")],
        loc="upper center", bbox_to_anchor=(0.53, 0.925), ncol=2, frameon=False, fontsize=8.0,
    )
    fig.suptitle("Supplementary Figure 16e–g: Rare-Cell Marker Recovery Across All 12 Models in Pancreas", fontsize=9.8, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.12, right=0.985, top=0.81, bottom=0.13, wspace=0.16)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S16e-g.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s16efg_rare_summary.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s16efg_rare_summary.pdf")
    args = p.parse_args()
    print("Saved", plot_s16efg(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
