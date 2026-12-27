#!/usr/bin/env python3
"""Reproduce Supplementary Figure S21: Retrieval Accuracy vs. Marker Recovery Correlation.

Matches the clean 12-method marker+color+shared-legend design of Manuscript Supplementary
Figure 21 (circles for FMs, squares for TMs, OLS trendline, zero label collisions).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

# Harmonized 12-method palette & marker shape (FM = circle, TM = square), matching original S21
METHOD_STYLE = {
    "SCimilarity":    ("#1F4E79", "o"),
    "scFoundation":   ("#2E86AB", "o"),
    "UCE":            ("#2E7D6F", "o"),
    "CellPLM":        ("#56A3A6", "o"),
    "scMuLan":        ("#4C72B0", "o"),
    "scGPT":          ("#7B5AA6", "o"),
    "Geneformer":     ("#C4732A", "o"),
    "CellFishing.jl": ("#D95F02", "s"),
    "scVI":           ("#E6A024", "s"),
    "LDVAE":          ("#C0392B", "s"),
    "CellBlast":      ("#A65628", "s"),
    "PCA":            ("#64748B", "s"),
}
METHOD_ORDER = list(METHOD_STYLE.keys())


def plot_s21(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.4)
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42

    sub_all = df[df["method"] != "Random"].copy()
    datasets = [
        d for d in ["PBMC-Ding", "Pancreas", "Arterial-RCA", "Arterial-Aorta", "Limb-Embryo"]
        if d in sub_all["dataset"].unique()
    ]
    metrics = [
        ("marker_recall", "Marker Recall@100"),
        ("marker_precision", "Marker Precision@100"),
        ("marker_f1", "Marker F1@100"),
    ]
    fig, axes = plt.subplots(len(datasets), 3, figsize=(9.4, 2.05 * len(datasets) + 0.85), dpi=300)
    axes = np.array([axes]) if len(datasets) == 1 else axes

    letters = "abcdefghijklmno"
    panel_idx = 0
    for r, ds in enumerate(datasets):
        sub = sub_all[sub_all["dataset"] == ds].dropna(subset=["retrieval_accuracy"])
        for c, (mcol, mlabel) in enumerate(metrics):
            ax = axes[r, c]
            x = sub["retrieval_accuracy"].to_numpy(float)
            y = sub[mcol].to_numpy(float)

            # OLS visual trendline
            if len(x) >= 3 and np.nanstd(x) > 1e-12:
                slope, intercept = np.polyfit(x, y, 1)
                xs = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 50)
                ax.plot(xs, slope * xs + intercept, color="#94A3B8", ls="--", lw=1.0, zorder=2)

            for _, row in sub.iterrows():
                m = str(row["method"])
                col, mk = METHOD_STYLE.get(m, ("#4B5563", "o"))
                ax.scatter(
                    float(row["retrieval_accuracy"]),
                    float(row[mcol]),
                    c=col,
                    marker=mk,
                    s=38 if mk == "o" else 34,
                    ec="#FFFFFF",
                    lw=0.55,
                    zorder=4,
                )

            if len(x) >= 3:
                rho = float(spearmanr(x, y).statistic)
                ax.text(
                    0.04,
                    0.94,
                    f"Spearman ρ = {rho:.3f} (n = {len(x)})",
                    transform=ax.transAxes,
                    fontsize=6.6,
                    va="top",
                    ha="left",
                    color="#111827",
                    bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.78, "pad": 1.2},
                    zorder=6,
                )

            dx = max(float(np.nanmax(x) - np.nanmin(x)), 0.05)
            dy = max(float(np.nanmax(y) - np.nanmin(y)), 0.01)
            ax.set_xlim(float(np.nanmin(x)) - 0.10 * dx, float(np.nanmax(x)) + 0.10 * dx)
            ax.set_ylim(float(np.nanmin(y)) - 0.10 * dy, float(np.nanmax(y)) + 0.24 * dy)

            if panel_idx < len(letters):
                ax.text(
                    -0.14,
                    1.06,
                    letters[panel_idx],
                    transform=ax.transAxes,
                    fontsize=9.5,
                    fontweight="bold",
                    color="#111827",
                )
            panel_idx += 1

            if r == 0:
                ax.set_title(mlabel, fontsize=8.4, fontweight="normal", pad=8)
            if c == 0:
                ax.set_ylabel(ds, fontsize=8.2, fontweight="normal")
            if r == len(datasets) - 1:
                ax.set_xlabel("Retrieval Accuracy (5-metric mean)", fontsize=7.4)
            ax.grid(True, ls=":", color="#CBD5E1", alpha=0.55, zorder=0)

    # Shared bottom legend (FM circles on row 1, TM squares on row 2)
    handles = [
        Line2D(
            [0],
            [0],
            marker=METHOD_STYLE[m][1],
            color="none",
            markerfacecolor=METHOD_STYLE[m][0],
            markeredgecolor="#FFFFFF",
            markeredgewidth=0.5,
            markersize=6.2,
            label=f"{m} ({'FM' if METHOD_STYLE[m][1] == 'o' else 'TM'})",
        )
        for m in METHOD_ORDER
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.008),
        ncol=6,
        frameon=False,
        fontsize=6.8,
        columnspacing=1.0,
        handletextpad=0.35,
    )
    fig.subplots_adjust(wspace=0.25, hspace=0.36, top=0.955, bottom=0.105, left=0.095, right=0.985)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S21.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s20_s21_marker_recovery_postfix.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s21_accuracy_marker_correlation.pdf")
    args = p.parse_args()
    print("Saved", plot_s21(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
