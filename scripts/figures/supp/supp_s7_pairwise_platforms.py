#!/usr/bin/env python3
"""Reproduce Supplementary Figure 7 (Response Figure R7): Pairwise cross-platform retrieval heatmaps.

Plots model-averaged Top-50 majority-vote retrieval accuracy across pairwise query-vs-reference
sequencing platforms on PBMC-Ding (9x9) and Pancreas (4x4) using unified typography, harmonized
platform naming, and a shared colorbar.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure


def _draw_heatmap(
    ax: plt.Axes,
    df: pd.DataFrame,
    panel_letter: str,
    title: str,
    vmin: float,
    vmax: float,
    cell_fontsize: float,
) -> plt.cm.ScalarMappable:
    vals = df.to_numpy(dtype=float)
    masked = np.ma.masked_invalid(vals)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(color="#F8FAFC")

    im = ax.imshow(masked, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
    n = len(df)
    labels = list(df.index)

    # Crisp white cell borders
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=7.6)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="#FFFFFF", linestyle="-", linewidth=1.1)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.tick_params(which="major", length=2.5, width=0.65, pad=3.0)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(0.7)

    for i in range(n):
        for j in range(n):
            v = vals[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center", fontsize=cell_fontsize, color="#94A3B8")
            else:
                txt_color = "#FFFFFF" if v >= 0.75 else "#111827"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=cell_fontsize, color=txt_color)

    ax.set_xlabel("Reference platform", fontsize=8.4, labelpad=4.0)
    ax.set_ylabel("Query platform", fontsize=8.4, labelpad=4.0)
    ax.set_title(title, fontsize=9.2, fontweight="normal", pad=8.0, loc="left")
    ax.text(
        -0.045,
        1.028,
        panel_letter,
        transform=ax.transAxes,
        fontsize=12.5,
        fontweight="bold",
        ha="right",
        va="bottom",
        color="#111827",
    )
    return im


def plot_s7(pbmc_csv: Path, pancreas_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    pbmc_df = pd.read_csv(pbmc_csv, index_col=0)
    panc_df = pd.read_csv(pancreas_csv, index_col=0)

    vmin, vmax = 0.45, 0.92
    fig = plt.figure(figsize=(8.6, 4.35), dpi=300)
    # Explicit top- and bottom-aligned square axes so panels a, b, and colorbar share exact vertical bounds
    h = 0.64
    y0 = 0.255
    w_sq = h * (4.35 / 8.6)  # exact square width in figure fraction (~0.3237)
    ax_pbmc = fig.add_axes([0.150, y0, w_sq, h])
    h_b = h * 0.84
    w_b = w_sq * 0.84
    ax_panc = fig.add_axes([0.585, y0 + (h - h_b), w_b, h_b])
    cax = fig.add_axes([0.892, y0, 0.017, h])

    im = _draw_heatmap(
        ax_pbmc,
        pbmc_df,
        panel_letter="a",
        title="PBMC-Ding (averaged across 12 models)",
        vmin=vmin,
        vmax=vmax,
        cell_fontsize=7.3,
    )
    _draw_heatmap(
        ax_panc,
        panc_df,
        panel_letter="b",
        title="Pancreas (averaged across 12 models)",
        vmin=vmin,
        vmax=vmax,
        cell_fontsize=8.2,
    )

    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Top-50 vote accuracy", fontsize=8.2, labelpad=6.0)
    cbar.ax.tick_params(labelsize=7.5, width=0.65, length=2.5)
    cbar.outline.set_edgecolor("#CBD5E1")
    cbar.outline.set_linewidth(0.7)

    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figure 7 (pairwise cross-platform matrices).")
    parser.add_argument("--pbmc", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s7_pbmc_pairwise_platforms.csv")
    parser.add_argument("--pancreas", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s7_pancreas_pairwise_platforms.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s7_pairwise_platforms.pdf")
    args = parser.parse_args()
    print("Saved", plot_s7(args.pbmc, args.pancreas, args.out))


if __name__ == "__main__":
    main()
