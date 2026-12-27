#!/usr/bin/env python3
"""Reproduce Main Figure 5f: Compress-Adapt Cell Type Accuracy grouped bar chart.

Reads ``results/source_data/fig5/fig5f_compress_adapt_acc.csv`` (7 foundation models across
Original, VAE-32, VAE-64, VAE-128 plus scVI baseline on Pancreas Smart-seq2) and plots
Manuscript Figure 5f.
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

SERIES = ["Original", "VAE-32", "VAE-64", "VAE-128"]
COLORS = ["#9FB9D0", "#769EC2", "#4E82B4", "#27649F"]


def plot_fig5f(input_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    df = pd.read_csv(input_csv)
    models = df["Model"].tolist()

    fig, ax = plt.subplots(figsize=(4.4, 3.1), dpi=300)
    x = np.arange(len(models))
    w = 0.19

    for s_i, col in enumerate(SERIES):
        vals = df[col].to_numpy(dtype=float)
        mask = ~np.isnan(vals)
        offsets = x[mask] + (s_i - 1.5) * w
        ax.bar(offsets, vals[mask], width=w * 0.92, color=COLORS[s_i], edgecolor="#222222", lw=0.45, label=col)

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=90, fontsize=7.8)
    ax.set_ylabel("Cell Type Accuracy", fontsize=8.6)
    ax.set_ylim(0.60, 1.01)
    ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.legend(loc="upper left", bbox_to_anchor=(0.01, 1.06), ncol=2, frameon=False, fontsize=7.2, handlelength=1.2)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.1)
        ax.spines[sp].set_color("#000000")
    ax.tick_params(direction="out", width=1.0, length=3.8, colors="#000000")
    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 5f (Compress-Adapt accuracy).")
    parser.add_argument(
        "--input",
        type=Path,
        default=SOURCE_DATA_DIR / "fig5" / "fig5f_compress_adapt_acc.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig5" / "fig5f_compress_adapt_acc.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig5f(args.input, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
