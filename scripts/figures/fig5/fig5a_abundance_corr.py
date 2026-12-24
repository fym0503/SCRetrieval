#!/usr/bin/env python3
"""Reproduce Main Figure 5a: Cell-type abundance vs. retrieval accuracy correlation violins.

Reads ``results/source_data/fig5/fig5a_abundance_map_corr.csv`` (or ``--metric nDCG`` for
the R1 sensitivity companion ``fig5a_abundance_ndcg_corr.csv``) and plots the distribution
of Spearman correlation coefficients across benchmark datasets for all 12 methods.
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

RENAME = {
    "Cellfishing.jl": "CellFishing.jl",
    "scMulan": "scMuLan",
}


def plot_fig5a(input_csv: Path, out_path: Path, metric_label: str = "MAP") -> Path:
    apply_nature_style(base_font=8.0)
    df = pd.read_csv(input_csv, index_col=0)
    df.columns = [RENAME.get(c, c) for c in df.columns]
    methods = list(df.columns)
    data = [df[m].dropna().to_numpy(dtype=float) for m in methods]

    fig, ax = plt.subplots(figsize=(5.4, 3.2), dpi=300)
    positions = np.arange(len(methods))
    vp = ax.violinplot(data, positions=positions, widths=0.72, showextrema=False, showmedians=False)
    for body in vp["bodies"]:
        body.set_facecolor("#7FB3D5")
        body.set_edgecolor("#1F5A8A")
        body.set_linewidth(0.85)
        body.set_alpha(0.75)

    ax.axhline(0.0, color="#111111", linestyle=":", linewidth=0.9, zorder=1)
    for idx, vals in enumerate(data):
        med = float(np.median(vals))
        ax.plot([idx - 0.16, idx + 0.16], [med, med], color="#111111", lw=1.2, zorder=4)
        ax.scatter(np.full(len(vals), idx), vals, s=11, color="#0B2545", alpha=0.85, zorder=5)

    ax.set_xticks(positions)
    ax.set_xticklabels(methods, rotation=45, ha="right", fontsize=7.6)
    ax.set_ylabel(f"Correlation (Cell Count, {metric_label})", fontsize=8.4)
    ax.set_ylim(-0.72, 1.05)
    ax.set_yticks([-0.5, 0.0, 0.5, 1.0])
    ax.grid(axis="y", linestyle=":", linewidth=0.45, color="#CBD5E1", alpha=0.7)
    ax.set_axisbelow(True)

    fig.tight_layout()
    return save_figure(fig, out_path)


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
