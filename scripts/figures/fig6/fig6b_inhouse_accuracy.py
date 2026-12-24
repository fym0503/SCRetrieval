#!/usr/bin/env python3
"""Reproduce Main Figure 6b: Focused AD Atlas retrieval accuracy on in-house scRNA-seq & ST.

Reads ``results/source_data/fig6/fig6b_inhouse_sc_acc.csv`` and
``results/source_data/fig6/fig6b_inhouse_st_acc.csv`` (5 accuracy metrics x 12 methods)
and renders 1:1 GraphPad Prism-style mean +/- SD bars sorted ascending left-to-right
with exact Prism 12-step cyan-blue fills, thick pure-black bar borders, and beeswarmed
black upward-triangle metric points matching Manuscript Figure 6b.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, save_figure

# Pixel-sampled 12-step GraphPad Prism cyan-blue bar gradient from Manuscript Figure 6b
PRISM_6B_COLORS = [
    "#E1F3F5",
    "#DFF2F4",
    "#C5E4ED",
    "#ACD9E5",
    "#A3D4E2",
    "#81C3DB",
    "#57B1D0",
    "#45A9CC",
    "#33A3CA",
    "#0E99C4",
    "#0997C4",
    "#0092C2",
]


def _prism_metric_offsets(vals: np.ndarray, y_span: float) -> np.ndarray:
    """Arrange 5 individual metric triangles cleanly inside a Prism bar width."""
    order = np.argsort(vals)
    tol = 0.032 * y_span
    clusters: list[list[int]] = []
    for idx in order:
        if not clusters or abs(float(vals[idx]) - float(vals[clusters[-1][-1]])) > tol:
            clusters.append([int(idx)])
        else:
            clusters[-1].append(int(idx))

    offsets = np.zeros(len(vals), dtype=float)
    spread_map = {
        1: [0.0],
        2: [-0.14, +0.14],
        3: [-0.19, 0.0, +0.19],
        4: [-0.21, -0.07, +0.07, +0.21],
        5: [-0.22, -0.11, 0.0, +0.11, +0.22],
    }
    for cl in clusters:
        xs = spread_map.get(len(cl), np.linspace(-0.22, 0.22, len(cl)).tolist())
        for idx, dx in zip(cl, xs):
            offsets[idx] = float(dx)
    return offsets


def _draw_panel(ax: plt.Axes, csv_path: Path, title: str, ylim: tuple[float, float], yticks: list[float]) -> None:
    df = pd.read_csv(csv_path)
    methods = [c for c in df.columns if c != "metric"]
    means = pd.Series({m: float(df[m].mean()) for m in methods}).sort_values(ascending=True)
    sds = pd.Series({m: float(df[m].std(ddof=1)) for m in methods})
    order = means.index.tolist()

    x = np.arange(len(order), dtype=float)
    n = len(order)
    if n == len(PRISM_6B_COLORS):
        colors = PRISM_6B_COLORS
    else:
        idxs = np.linspace(0, len(PRISM_6B_COLORS) - 1, n).round().astype(int)
        colors = [PRISM_6B_COLORS[i] for i in idxs]

    ax.bar(
        x,
        [float(means.loc[m]) for m in order],
        width=0.66,
        color=colors,
        edgecolor="#000000",
        linewidth=1.65,
        zorder=2,
    )
    ax.errorbar(
        x,
        [float(means.loc[m]) for m in order],
        yerr=[float(sds.loc[m]) for m in order],
        fmt="none",
        ecolor="#000000",
        elinewidth=1.15,
        capsize=4.2,
        capthick=1.15,
        zorder=3,
    )

    y_span = ylim[1] - ylim[0]
    for idx, m in enumerate(order):
        pts = df[m].dropna().to_numpy(dtype=float)
        dxs = _prism_metric_offsets(pts, y_span)
        ax.scatter(
            np.full(len(pts), idx, dtype=float) + dxs,
            pts,
            marker="^",
            s=12.5,
            color="#000000",
            linewidths=0,
            zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=45, ha="right", rotation_mode="anchor", fontsize=11.6)
    ax.set_xlim(-0.82, len(order) - 0.18)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:.1f}" for y in yticks], fontsize=11.6)
    ax.set_title(title, fontsize=13.5, pad=6.0, color="#000000")
    ax.spines["left"].set_bounds(ylim[0], ylim[1])
    ax.spines["bottom"].set_bounds(-0.82, len(order) - 0.18)


def plot_fig6b(sc_csv: Path, st_csv: Path, out_path: Path) -> Path:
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
            "axes.linewidth": 1.15,
            "xtick.major.width": 1.15,
            "ytick.major.width": 1.15,
            "xtick.major.size": 5.5,
            "ytick.major.size": 5.5,
            "xtick.major.pad": 4.5,
            "ytick.major.pad": 4.5,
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

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.55), dpi=300)
    _draw_panel(axes[0], sc_csv, "scRNA-seq", (0.0, 0.8), [0.0, 0.2, 0.4, 0.6, 0.8])
    _draw_panel(axes[1], st_csv, "Spatial Transcriptomics", (0.0, 0.6), [0.0, 0.2, 0.4, 0.6])
    fig.subplots_adjust(left=0.065, right=0.985, top=0.89, bottom=0.28, wspace=0.18)
    return save_figure(fig, out_path, pad_inches=0.08)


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
