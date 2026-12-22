#!/usr/bin/env python3
"""Reproduce Main Figure 6b: Focused AD Atlas retrieval accuracy on in-house scRNA-seq & ST.

Reads ``results/source_data/fig6/fig6b_inhouse_sc_acc.csv`` and
``results/source_data/fig6/fig6b_inhouse_st_acc.csv`` (5 accuracy metrics x 12 methods)
and renders mean +/- SD bars with overlaid metric dots sorted ascending left-to-right,
matching Manuscript Figure 6b.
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


def _draw_panel(ax: plt.Axes, csv_path: Path, title: str, ylim: tuple[float, float], yticks: list[float]) -> None:
    df = pd.read_csv(csv_path)
    methods = [c for c in df.columns if c != "metric"]
    means = pd.Series({m: float(df[m].mean()) for m in methods}).sort_values(ascending=True)
    sds = pd.Series({m: float(df[m].std(ddof=1)) for m in methods})
    order = means.index.tolist()

    x = np.arange(len(order))
    norm = Normalize(vmin=float(means.min()), vmax=float(means.max()))
    colors = [CMAP_PRISM_BLUE(norm(float(means.loc[m]))) for m in order]

    ax.bar(
        x,
        [means.loc[m] for m in order],
        width=0.72,
        color=colors,
        edgecolor="#111111",
        linewidth=0.65,
        yerr=[sds.loc[m] for m in order],
        capsize=2.2,
        error_kw={"elinewidth": 0.75, "ecolor": "#111111"},
        zorder=2,
    )

    for idx, m in enumerate(order):
        pts = df[m].to_numpy(dtype=float)
        ax.scatter(
            np.full(len(pts), idx),
            pts,
            marker="^",
            s=8,
            color="#111111",
            alpha=0.85,
            zorder=4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=45, ha="right", fontsize=7.6)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_ylabel("Retrieval Accuracy", fontsize=8.4)
    ax.set_title(title, fontsize=9.0, pad=5)
    ax.grid(axis="y", linestyle=":", linewidth=0.45, color="#CBD5E1", alpha=0.75)
    ax.set_axisbelow(True)


def plot_fig6b(sc_csv: Path, st_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), dpi=300)
    _draw_panel(axes[0], sc_csv, "scRNA-seq", (0.0, 0.82), [0.0, 0.2, 0.4, 0.6, 0.8])
    _draw_panel(axes[1], st_csv, "Spatial Transcriptomics", (0.0, 0.62), [0.0, 0.2, 0.4, 0.6])
    fig.tight_layout(w_pad=1.8)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 6b (Focused AD Atlas accuracy).")
    parser.add_argument("--sc-csv", type=Path, default=SOURCE_DATA_DIR / "fig6" / "fig6b_inhouse_sc_acc.csv")
    parser.add_argument("--st-csv", type=Path, default=SOURCE_DATA_DIR / "fig6" / "fig6b_inhouse_st_acc.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "fig6" / "fig6b_inhouse_accuracy.pdf")
    args = parser.parse_args()
    saved = plot_fig6b(args.sc_csv, args.st_csv, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
