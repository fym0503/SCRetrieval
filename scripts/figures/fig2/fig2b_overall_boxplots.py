#!/usr/bin/env python3
"""Reproduce Main Figure 2b: Overall retrieval Accuracy, Diversity, and Fairness boxplots.

Reads ``results/source_data/fig2/fig2_benchmark_8ds_12methods.csv`` and plots the
distribution across all 8 datasets for each of the 12 benchmarked search engines,
ordered from highest to lowest mean score per metric category.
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
from _style import CMAP_PRISM_BLUE, DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure


def plot_fig2b(input_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    df = pd.read_csv(input_csv)

    acc_col = "r2_accuracy_official" if "r2_accuracy_official" in df.columns else "r2_accuracy_composite"
    div_col = "r2_diversity_official" if "r2_diversity_official" in df.columns else "r2_diversity_composite"
    fair_col = "r2_fairness_official" if "r2_fairness_official" in df.columns else "r2_fairness"

    specs = [
        (acc_col, "Accuracy", "Overall Retrieval Accuracy"),
        (div_col, "Diversity", "Overall Retrieval Diversity"),
        (fair_col, "Fairness", "Overall Retrieval Fairness"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.6), dpi=300)

    for ax, (col, ylabel, title) in zip(axes, specs):
        means = df.groupby("method")[col].mean().sort_values(ascending=False)
        order = means.index.tolist()
        data = [df.loc[df["method"] == m, col].dropna().to_numpy(dtype=float) for m in order]

        norm = Normalize(vmin=float(means.min()), vmax=float(means.max()))
        bp = ax.boxplot(
            data,
            positions=np.arange(len(order)),
            widths=0.58,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.1},
            whiskerprops={"color": "#222222", "linewidth": 0.8},
            capprops={"color": "#222222", "linewidth": 0.8},
            boxprops={"edgecolor": "#222222", "linewidth": 0.8},
        )
        rng = np.random.default_rng(42)
        for idx, (patch, m, vals) in enumerate(zip(bp["boxes"], order, data)):
            patch.set_facecolor(CMAP_PRISM_BLUE(norm(float(means.loc[m]))))
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(
                np.full(len(vals), idx) + jitter,
                vals,
                marker="^",
                s=10,
                color="#111111",
                alpha=0.80,
                linewidths=0,
                zorder=3,
            )

        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels(order, rotation=45, ha="right", fontsize=7.5)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel(ylabel, fontsize=8.5)
        ax.set_title(title, fontsize=9.0, pad=6)
        ax.grid(axis="y", linestyle=":", linewidth=0.5, color="#CBD5E1", alpha=0.8)
        ax.set_axisbelow(True)

    fig.tight_layout(w_pad=1.6)
    return save_figure(fig, out_path)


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
