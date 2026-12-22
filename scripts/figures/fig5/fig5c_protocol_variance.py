#!/usr/bin/env python3
"""Reproduce Main Figure 5c: PBMC protocol variance 3-column heatmap.

Reads ``results/source_data/fig5/fig5c_protocol_variance.csv`` and renders the 9-protocol
by 3-metric heatmap (FM - TM Effect Size, Average Read, Retrieval Accuracy) with
independent Blues color scales per column matching Manuscript Figure 5c.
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


def plot_fig5c(input_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    df = pd.read_csv(input_csv)
    protocols = df["Protocol"].tolist()
    cols = [
        ("FM_TM_Effect_Size", "FM - TM\nEffect Size", 0.3, 2.05),
        ("Average_Read", "Average\nRead", 0.0, 11.0),
        ("Retrieval_Accuracy", "Retrieval\nAccuracy", 0.55, 0.92),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(4.1, 3.8), dpi=300, gridspec_kw={"wspace": 0.0})
    cmap = plt.cm.Blues

    for c_i, (col, label, vmin, vmax) in enumerate(cols):
        ax = axes[c_i]
        vals = df[col].to_numpy(dtype=float).reshape(-1, 1)
        ax.imshow(vals, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

        for r_i, v in enumerate(vals[:, 0]):
            frac = (v - vmin) / max(vmax - vmin, 1e-6)
            txt_col = "#FFFFFF" if frac > 0.55 else "#111111"
            ax.text(0, r_i, f"{v:.2f}", ha="center", va="center", fontsize=7.8, color=txt_col)

        ax.set_xticks([0])
        ax.set_xticklabels([label], fontsize=7.6)
        ax.tick_params(axis="x", length=0, pad=5)
        if c_i == 0:
            ax.set_yticks(np.arange(len(protocols)))
            ax.set_yticklabels(protocols, fontsize=7.8)
            ax.tick_params(axis="y", length=2.5)
        else:
            ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#333333")
            sp.set_linewidth(0.6)

    fig.suptitle("Protocol Variance", fontsize=9.0, y=0.98)
    fig.subplots_adjust(left=0.38, right=0.97, top=0.90, bottom=0.14, wspace=0.0)
    return save_figure(fig, out_path)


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
