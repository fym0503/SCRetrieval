#!/usr/bin/env python3
"""Reproduce Supplementary Figure S21: Retrieval Accuracy vs. Marker Recovery Correlation (R2 Post-Fix)."""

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


def plot_s21(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.2)
    sub_all = df[df["method"] != "Random"].copy()
    datasets = [d for d in ["PBMC-Ding", "Pancreas", "Arterial-RCA", "Arterial-Aorta", "Limb-Embryo"] if d in sub_all["dataset"].unique()]
    metrics = [("marker_recall", "Marker Recall@100"), ("marker_precision", "Marker Precision@100"), ("marker_f1", "Marker F1@100")]
    fig, axes = plt.subplots(len(datasets), 3, figsize=(9.2, 2.15 * len(datasets)), dpi=300)
    axes = np.array([axes]) if len(datasets) == 1 else axes

    for r, ds in enumerate(datasets):
        sub = sub_all[sub_all["dataset"] == ds].dropna(subset=["retrieval_accuracy"])
        for c, (mcol, mlabel) in enumerate(metrics):
            ax = axes[r, c]
            x, y = sub["retrieval_accuracy"].to_numpy(float), sub[mcol].to_numpy(float)
            ax.scatter(x, y, c=["#2B5B84" if g == "FM" else "#D98A4E" for g in sub["group"]], s=36, ec="#1F2933", lw=0.45, zorder=4)
            if len(x) >= 3:
                ax.text(0.04, 0.89, f"Spearman ρ = {float(spearmanr(x, y).statistic):.3f} (n={len(x)})", transform=ax.transAxes, fontsize=6.4, fontweight="bold")
            dx, dy = max(float(np.nanmax(x) - np.nanmin(x)), 0.05), max(float(np.nanmax(y) - np.nanmin(y)), 0.01)
            ax.set_xlim(float(np.nanmin(x)) - 0.08 * dx, float(np.nanmax(x)) + 0.22 * dx)
            ax.set_ylim(float(np.nanmin(y)) - 0.10 * dy, float(np.nanmax(y)) + 0.16 * dy)
            for idx_pt, (xi, yi, m) in enumerate(zip(x, y, sub["method"])):
                ha = "right" if xi > float(np.nanmax(x)) - 0.12 * dx else "left"
                ax.annotate(m, (xi, yi), xytext=(-4 if ha == "right" else 3, 3 if idx_pt % 2 == 0 else -6), textcoords="offset points", ha=ha, fontsize=5.1, alpha=0.88)
            if r == 0: ax.set_title(mlabel, fontsize=8.2, fontweight="bold")
            if c == 0: ax.set_ylabel(ds, fontsize=8.0, fontweight="bold")
            if r == len(datasets) - 1: ax.set_xlabel("Retrieval Accuracy (5-metric mean)", fontsize=7.2)
            ax.grid(True, ls=":", alpha=0.35)

    fig.suptitle("Supplementary Figure 21: Retrieval Accuracy vs. Marker Recovery (R2 Post-Fix)", fontsize=9.8, fontweight="bold", y=0.99)
    fig.subplots_adjust(wspace=0.26, hspace=0.34, top=0.93, bottom=0.07, left=0.10, right=0.98)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S21.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s20_s21_marker_recovery_postfix.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s21_accuracy_marker_correlation.pdf")
    args = p.parse_args()
    print("Saved", plot_s21(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
