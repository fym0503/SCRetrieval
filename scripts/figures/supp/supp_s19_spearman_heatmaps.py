#!/usr/bin/env python3
"""Reproduce Supplementary Figure S19 (Heatmaps): Recall/Precision/F1 Spearman ρ agreement across K = 100..300."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure


def plot_s19_heatmaps(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.4)
    ks = [100, 150, 200, 250, 300]
    letters = ["c", "f", "i", "l", "o"]
    mcols, mlbls = ["recall", "precision", "f1"], ["Recall", "Precision", "F1"]
    fig, axes = plt.subplots(1, 5, figsize=(11.6, 2.75), dpi=300)
    im = None

    for ax, K, let in zip(axes, ks, letters):
        sub12 = df[(df["k_genes"] == K) & (df["method"] != "Random")].groupby("method")[mcols].mean()
        corr = np.array([[1.0 if i == j else float(spearmanr(sub12[mcols[i]], sub12[mcols[j]]).statistic) for j in range(3)] for i in range(3)])
        im = ax.imshow(corr, vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="equal")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{corr[i, j]:.3f}", ha="center", va="center", fontsize=6.8, fontweight="bold", color="#FFFFFF" if corr[i, j] >= 0.65 else "#111111")
        ax.set_xticks(range(3)); ax.set_xticklabels(mlbls, rotation=28, ha="right", fontsize=6.8)
        ax.set_yticks(range(3)); ax.set_yticklabels(mlbls if let == "c" else [], fontsize=6.8)
        ax.set_title(f"K = {K}", fontsize=8.2, fontweight="bold", loc="left", pad=5)
        ax.text(-0.22, 1.06, let, transform=ax.transAxes, fontsize=9.2, fontweight="bold", va="bottom", ha="left")
        for s in ("top", "right", "bottom", "left"):
            ax.spines[s].set_visible(True); ax.spines[s].set_linewidth(0.55)

    cb = fig.colorbar(im, cax=fig.add_axes([0.925, 0.22, 0.014, 0.62]))
    cb.set_label("Spearman ρ (12 methods)", fontsize=7.4); cb.set_ticks([0.0, 0.5, 1.0])
    fig.suptitle("Supplementary Figure 19 (c,f,i,l,o): Method-Ranking Agreement Among Recall, Precision, and F1", fontsize=9.6, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.065, right=0.905, top=0.80, bottom=0.22, wspace=0.24)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S19 Spearman heatmaps.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s18_s19_pbmc_topk_metrics.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s19_spearman_heatmaps.pdf")
    args = p.parse_args()
    print("Saved", plot_s19_heatmaps(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
