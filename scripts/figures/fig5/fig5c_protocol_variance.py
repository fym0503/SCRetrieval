#!/usr/bin/env python3
"""Reproduce Main Figure 5c: PBMC protocol variance 3-column heatmap.

Reads ``results/source_data/fig5/fig5c_protocol_variance.csv`` and renders the 9-protocol
by 3-metric heatmap (FM - TM Effect Size, Average Read, Retrieval Accuracy) with
independent linear GraphPad Prism blue scales (#FFFFFF -> #1D77B5) per column.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, save_figure

PRISM_CMAP_5C = LinearSegmentedColormap.from_list("prism_5c", ["#FFFFFF", "#1D77B5"])


def plot_fig5c(input_csv: Path, out_path: Path) -> Path:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "text.color": "#000000",
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    df = pd.read_csv(input_csv)
    protocols = df["Protocol"].tolist()
    cols = [
        ("FM_TM_Effect_Size", "FM - TM\nEffect Size"),
        ("Average_Read", "Average\nRead"),
        ("Retrieval_Accuracy", "Retrieval\nAccuracy"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(4.05, 4.10), dpi=300, gridspec_kw={"wspace": 0.0})

    for c_i, (col, label) in enumerate(cols):
        ax = axes[c_i]
        vals = df[col].to_numpy(dtype=float)
        vmin, vmax = float(vals.min()), float(vals.max())
        ax.imshow(vals.reshape(-1, 1), cmap=PRISM_CMAP_5C, vmin=vmin, vmax=vmax, aspect="auto")

        for r_i, v in enumerate(vals):
            frac = (v - vmin) / max(vmax - vmin, 1e-9)
            txt_col = "#FFFFFF" if frac > 0.78 else "#000000"
            ax.text(0, r_i, f"{v:.2f}", ha="center", va="center", fontsize=11.8, color=txt_col)

        ax.set_xticks([0])
        ax.set_xticklabels([label], fontsize=10.2, color="#000000")
        ax.tick_params(axis="x", length=0, pad=6)
        if c_i == 0:
            ax.set_yticks(np.arange(len(protocols)))
            ax.set_yticklabels(protocols, fontsize=11.0, color="#000000")
            ax.tick_params(axis="y", length=3.5, width=0.9, pad=3, color="#333333")
        else:
            ax.set_yticks([])

        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#595959")
            sp.set_linewidth(0.8)

    fig.subplots_adjust(left=0.45, right=0.98, top=0.96, bottom=0.14, wspace=0.0)
    return save_figure(fig, out_path, pad_inches=0.06)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 5c (PBMC protocol variance heatmap).")
    parser.add_argument(
        "--input",
        type=Path,
        default=SOURCE_DATA_DIR / "fig5" / "fig5c_protocol_variance.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig5" / "fig5c_protocol_variance.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig5c(args.input, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
