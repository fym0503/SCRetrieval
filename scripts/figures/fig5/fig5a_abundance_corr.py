#!/usr/bin/env python3
"""Reproduce Main Figure 5a: Cell-type abundance vs. retrieval accuracy correlation violins.

Reads ``results/source_data/fig5/fig5a_abundance_map_corr.csv`` (or ``--metric nDCG`` for
the R1 sensitivity companion ``fig5a_abundance_ndcg_corr.csv``) and renders 1:1 GraphPad
Prism-style truncated violins sorted by median Pearson correlation across datasets.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, FM_METHODS, SOURCE_DATA_DIR, save_figure

PRISM_PARAM_TM = "#C2D4F0"
PRISM_FM = "#5A9BC8"
PRISM_LSH = "#2B7BB9"

RENAME = {
    "Cellfishing.jl": "CellFishing.jl",
    "scMulan": "scMuLan",
}


def _beeswarm_offsets(vals: np.ndarray, tol: float = 0.06, step: float = 0.15, max_off: float = 0.25) -> np.ndarray:
    order = np.argsort(vals)
    offsets = np.zeros(len(vals), dtype=float)
    placed_y: list[float] = []
    placed_x: list[float] = []
    for idx in order:
        y = float(vals[idx])
        close_x = [px for py, px in zip(placed_y, placed_x) if abs(y - py) < tol]
        dx = 0.0
        if close_x:
            for k in range(1, 5):
                found = False
                for sign in (-1.0, 1.0):
                    cand = sign * k * step
                    if abs(cand) <= max_off and all(abs(cand - cx) > step * 0.7 for cx in close_x):
                        dx = cand
                        found = True
                        break
                if found:
                    break
        offsets[idx] = dx
        placed_y.append(y)
        placed_x.append(dx)
    return offsets


def plot_fig5a(input_csv: Path, out_path: Path, metric_label: str = "MAP") -> Path:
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
            "axes.linewidth": 1.25,
            "xtick.major.width": 1.25,
            "ytick.major.width": 1.25,
            "xtick.major.size": 5.0,
            "ytick.major.size": 5.0,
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

    df = pd.read_csv(input_csv, index_col=0)
    df.columns = [RENAME.get(c, c) for c in df.columns]
    methods = list(df.median(axis=0).sort_values().index)

    fig, ax = plt.subplots(figsize=(4.2, 3.9), dpi=300)
    ax.axhline(0.0, color="#000000", linestyle=(0, (1.3, 2.2)), linewidth=1.3, zorder=1)

    half_width = 0.32
    for idx, m in enumerate(methods):
        vals = df[m].dropna().to_numpy(dtype=float)
        vmin, vmax = float(vals.min()), float(vals.max())
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])

        if m == "CellFishing.jl":
            col = PRISM_LSH
        elif m in FM_METHODS:
            col = PRISM_FM
        else:
            col = PRISM_PARAM_TM

        ys = np.linspace(vmin, vmax, 220)
        kde = gaussian_kde(vals, bw_method=0.48)
        dens = np.maximum(kde(ys) / kde(ys).max() * half_width, 0.055)

        ax.fill_betweenx(ys, idx - dens, idx + dens, facecolor=col, edgecolor="none", zorder=2)
        ax.plot(idx - dens, ys, color="#000000", lw=1.05, zorder=3)
        ax.plot(idx + dens, ys, color="#000000", lw=1.05, zorder=3)
        ax.plot([idx - dens[0], idx + dens[0]], [ys[0], ys[0]], color="#000000", lw=1.05, zorder=3)
        ax.plot([idx - dens[-1], idx + dens[-1]], [ys[-1], ys[-1]], color="#000000", lw=1.05, zorder=3)

        for qv, ls, lw in [(q50, "-", 1.45), (q25, (0, (1.2, 1.6)), 0.95), (q75, (0, (1.2, 1.6)), 0.95)]:
            w_q = float(np.interp(qv, ys, dens))
            ax.plot([idx - w_q, idx + w_q], [qv, qv], color="#000000", linestyle=ls, linewidth=lw, zorder=4)

        dxs = _beeswarm_offsets(vals)
        for y_pt, dx in zip(vals, dxs):
            w_pt = float(np.interp(y_pt, ys, dens))
            dx_clip = float(np.clip(dx, -max(w_pt * 0.85, 0.06), max(w_pt * 0.85, 0.06)))
            ax.scatter([idx + dx_clip], [y_pt], s=14.0, color="#000000", linewidths=0, zorder=5)

    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=45, ha="right", rotation_mode="anchor", fontsize=10.5)
    ax.set_ylabel(f"Correlation (Abundance Rank, {metric_label})", fontsize=12.0, labelpad=4)
    ax.set_xlim(-0.75, len(methods) - 0.25)
    ax.set_ylim(-0.75, 1.0)
    ax.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax.tick_params(axis="y", labelsize=11.5)

    fig.subplots_adjust(left=0.22, right=0.98, top=0.96, bottom=0.28)
    return save_figure(fig, out_path, pad_inches=0.06)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 5a (abundance-accuracy correlation).")
    parser.add_argument("--metric", choices=["MAP", "nDCG"], default="MAP")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig5" / "fig5a_abundance_corr.pdf",
    )
    args = parser.parse_args()
    default_csv = (
        SOURCE_DATA_DIR / "fig5" / "fig5a_abundance_map_corr.csv"
        if args.metric == "MAP"
        else SOURCE_DATA_DIR / "fig5" / "fig5a_abundance_ndcg_corr.csv"
    )
    saved = plot_fig5a(args.input or default_csv, args.out, metric_label=args.metric)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
