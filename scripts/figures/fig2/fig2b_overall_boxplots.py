#!/usr/bin/env python3
"""Reproduce Main Figure 2b: Overall retrieval Accuracy, Diversity, and Fairness boxplots.

Reads ``results/source_data/fig2/fig2_benchmark_8ds_12methods.csv`` and plots the
distribution across all 8 datasets for each of the 12 benchmarked search engines in
exact GraphPad Prism ascending style matching Manuscript Figure 2b (min-to-max whiskers,
overlaid black dataset triangles, Prism cyan-blue gradient, zero gridlines).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import CMAP_PRISM_BLUE, DEFAULT_OUT_DIR, SOURCE_DATA_DIR, save_figure


def plot_fig2b(input_csv: Path, out_path: Path) -> Path:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "text.color": "#000000",
            "axes.edgecolor": "#000000",
            "axes.labelcolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "axes.linewidth": 0.9,
            "xtick.major.width": 0.9,
            "ytick.major.width": 0.9,
            "xtick.major.size": 3.8,
            "ytick.major.size": 3.8,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    df = pd.read_csv(input_csv)

    acc_col = next(c for c in ("r2_accuracy_official", "r2_accuracy_composite", "accuracy_composite") if c in df.columns)
    div_col = next(c for c in ("r2_diversity_official", "r2_diversity_composite", "diversity_composite") if c in df.columns)
    fair_col = next(c for c in ("r2_fairness_official", "r2_fairness", "fairness_composite") if c in df.columns)

    specs = [
        (acc_col, "Retrieval Accuracy", (0.0, 1.02), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
        (div_col, "Retrieval Diversity", (0.0, 0.82), [0.0, 0.2, 0.4, 0.6, 0.8]),
        (fair_col, "Retrieval Fairness", (0.0, 1.02), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.95), dpi=300)

    for ax, (col, title, ylim, yticks) in zip(axes, specs):
        piv = df.pivot(index="dataset", columns="method", values=col)
        means = piv.mean(axis=0).sort_values(ascending=True)
        order = means.index.tolist()
        data = [piv[m].dropna().to_numpy(dtype=float) for m in order]

        norm = Normalize(vmin=float(means.min()), vmax=float(means.max()))
        bp = ax.boxplot(
            data,
            positions=np.arange(len(order)),
            widths=0.68,
            patch_artist=True,
            showfliers=False,
            whis=(0, 100),
            boxprops={"linewidth": 0.9, "edgecolor": "#000000"},
            whiskerprops={"linewidth": 0.85, "color": "#000000"},
            capprops={"linewidth": 0.85, "color": "#000000"},
            medianprops={"linewidth": 1.05, "color": "#000000"},
        )
        rng = np.random.default_rng(7)
        for idx, (patch, m, vals) in enumerate(zip(bp["boxes"], order, data)):
            patch.set_facecolor(CMAP_PRISM_BLUE(norm(float(means.loc[m]))))
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(
                np.full(len(vals), idx) + jitter,
                vals,
                marker="^",
                s=8.5,
                color="#000000",
                linewidths=0,
                zorder=4,
            )

        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels(order, rotation=45, ha="right", rotation_mode="anchor", fontsize=8.4)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f"{y:.1f}" for y in yticks], fontsize=8.4)
        ax.set_xlim(-0.75, len(order) - 0.25)
        ax.set_title(title, fontsize=10.2, pad=7.0, color="#000000")

    fig.subplots_adjust(left=0.055, right=0.985, top=0.88, bottom=0.29, wspace=0.20)
    return save_figure(fig, out_path, pad_inches=0.08)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 2b (overall benchmark boxplots).")
    parser.add_argument(
        "--input",
        type=Path,
        default=SOURCE_DATA_DIR / "fig2" / "fig2_benchmark_8ds_12methods.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig2" / "fig2b_overall_boxplots.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig2b(args.input, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
