#!/usr/bin/env python3
"""Reproduce Supplementary Figures S20 and S21: Multi-dataset marker recovery & accuracy coupling.

Reads ``results/source_data/supp/supp_s20_s21_marker_recovery_postfix.csv`` (evaluated on
Pancreas, Arterial-RCA, Arterial-Aorta, and Limb-Embryo using CellMarker 2.0 annotations
and R2 Major Comment #2 post-fix retrieval results) and renders:
  - S20: Top-100 CellMarker 2.0 marker recall across methods on Pancreas, Arterial-RCA,
    Arterial-Aorta, and Limb-Embryo (with random 100-gene baseline)
  - S21: Retrieval accuracy vs. marker recall, precision, and F1 scatter with Spearman ρ
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure


def plot_s20(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    datasets = [d for d in ["Pancreas", "Arterial-RCA", "Arterial-Aorta", "Limb-Embryo"] if d in df["dataset"].unique()]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), dpi=300)
    for ax, ds in zip(axes.flat, datasets):
        sub = df[df["dataset"] == ds].sort_values("marker_recall", ascending=False).reset_index(drop=True)
        x = np.arange(len(sub))
        colors = ["#C0392B" if m == "Random" else ("#2B5B84" if g == "FM" else "#D98A4E") for m, g in zip(sub["method"], sub["group"])]
        ax.bar(x, sub["marker_recall"].to_numpy(dtype=float), color=colors, edgecolor="#1F2933", linewidth=0.4, alpha=0.86)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["method"], rotation=38, ha="right", fontsize=6.6)
        ax.set_ylabel("Top-100 Marker Recall")
        ax.set_title(ds, fontsize=8.8, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.35)
    fig.legend(
        handles=[
            Patch(facecolor="#2B5B84", edgecolor="#1F2933", lw=0.4, label="Foundation Model (FM)"),
            Patch(facecolor="#D98A4E", edgecolor="#1F2933", lw=0.4, label="Traditional Method (TM)"),
            Patch(facecolor="#C0392B", edgecolor="#1F2933", lw=0.4, label="Random (100 genes)"),
        ],
        loc="upper center", bbox_to_anchor=(0.53, 0.945), ncol=3, frameon=False, fontsize=7.2,
    )
    fig.suptitle("Supplementary Figure 20: Marker Recovery Across Additional Datasets (R2 Post-Fix)", fontsize=9.8, fontweight="bold", y=0.985)
    fig.subplots_adjust(wspace=0.22, hspace=0.50, top=0.87, bottom=0.16, left=0.08, right=0.98)
    return save_figure(fig, out_path)


def plot_s21(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.2)
    sub_all = df[df["method"] != "Random"].copy()
    datasets = [d for d in ["PBMC-Ding", "Pancreas", "Arterial-RCA", "Arterial-Aorta", "Limb-Embryo"] if d in sub_all["dataset"].unique()]
    metrics = [("marker_recall", "Marker Recall@100"), ("marker_precision", "Marker Precision@100"), ("marker_f1", "Marker F1@100")]
    fig, axes = plt.subplots(len(datasets), 3, figsize=(9.2, 2.15 * len(datasets)), dpi=300)
    if len(datasets) == 1:
        axes = np.array([axes])

    for r, ds in enumerate(datasets):
        sub = sub_all[sub_all["dataset"] == ds].dropna(subset=["retrieval_accuracy"])
        for c, (mcol, mlabel) in enumerate(metrics):
            ax = axes[r, c]
            x = sub["retrieval_accuracy"].to_numpy(dtype=float)
            y = sub[mcol].to_numpy(dtype=float)
            colors = ["#2B5B84" if g == "FM" else "#D98A4E" for g in sub["group"]]
            ax.scatter(x, y, c=colors, s=36, edgecolors="#1F2933", linewidths=0.45, zorder=4)
            if len(x) >= 3:
                rho = float(spearmanr(x, y).statistic)
                ax.text(0.04, 0.89, f"Spearman ρ = {rho:.3f} (n={len(x)})", transform=ax.transAxes, fontsize=6.4, fontweight="bold")
            x_min, x_max = float(np.nanmin(x)), float(np.nanmax(x))
            y_min, y_max = float(np.nanmin(y)), float(np.nanmax(y))
            dx = max(x_max - x_min, 0.05)
            dy = max(y_max - y_min, 0.01)
            ax.set_xlim(x_min - 0.08 * dx, x_max + 0.22 * dx)
            ax.set_ylim(y_min - 0.10 * dy, y_max + 0.16 * dy)
            for idx_pt, (xi, yi, m) in enumerate(zip(x, y, sub["method"])):
                ha = "right" if xi > x_max - 0.12 * dx else "left"
                ox = -4 if ha == "right" else 3
                oy = 3 if (idx_pt % 2 == 0) else -6
                ax.annotate(m, (xi, yi), xytext=(ox, oy), textcoords="offset points", ha=ha, fontsize=5.1, alpha=0.88)
            if r == 0:
                ax.set_title(mlabel, fontsize=8.2, fontweight="bold")
            if c == 0:
                ax.set_ylabel(ds, fontsize=8.0, fontweight="bold")
            if r == len(datasets) - 1:
                ax.set_xlabel("Retrieval Accuracy (5-metric mean)", fontsize=7.2)
            ax.grid(True, linestyle=":", alpha=0.35)

    fig.suptitle("Supplementary Figure 21: Retrieval Accuracy vs. Marker Recovery (R2 Post-Fix)", fontsize=9.8, fontweight="bold", y=0.99)
    fig.subplots_adjust(wspace=0.26, hspace=0.34, top=0.93, bottom=0.07, left=0.10, right=0.98)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figures S20 and S21.")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s20_s21_marker_recovery_postfix.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR / "supp")
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    print("Saved", plot_s20(df, args.out_dir / "supp_s20_marker_recovery_4datasets.pdf"))
    print("Saved", plot_s21(df, args.out_dir / "supp_s21_accuracy_marker_correlation.pdf"))


if __name__ == "__main__":
    main()
