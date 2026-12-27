#!/usr/bin/env python3
"""Reproduce Main Figure 3b: Marker gene recovery Top-100 recall violin plot.

Reads ``results/source_data/fig3/fig3bc_top100_recall.csv`` (13 methods x 9 PBMC
sequencing platforms) and reproduces the violin + individual-platform distribution plot
ordered from highest to lowest mean Top-100 recall.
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

NAME_MAP = {
    "uce": "UCE",
    "scimilarity": "SCimilarity",
    "scMulan": "scMuLan",
    "cellfishing": "CellFishing.jl",
    "scfoundation": "scFoundation",
    "cellblast": "CellBlast",
    "geneformer": "Geneformer",
    "scgpt": "scGPT",
    "scvi": "scVI",
    "linearscvi": "LDVAE",
    "cellplm": "CellPLM",
    "pca": "PCA",
    "Random": "Random",
}


def load_recall_matrix(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "Unnamed: 0.1" in df.columns:
        df = df.drop(columns=["Unnamed: 0.1"])
    index_col = "Unnamed: 0" if "Unnamed: 0" in df.columns else df.columns[0]
    df = df.set_index(index_col)
    if "Row_Sum" in df.columns:
        df = df.drop(columns=["Row_Sum"])
    df.index = [NAME_MAP.get(str(m), str(m)) for m in df.index]
    return df.astype(float)


def plot_fig3b(input_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=8.5)
    mat = load_recall_matrix(input_csv)
    order = mat.mean(axis=1).sort_values(ascending=False).index.tolist()
    mat = mat.loc[order]

    fig, ax = plt.subplots(figsize=(5.0, 3.1), dpi=300)
    positions = np.arange(len(order))
    datasets = [mat.loc[m].dropna().to_numpy(dtype=float) for m in order]

    vp = ax.violinplot(datasets, positions=positions, widths=0.72, showextrema=False, showmedians=False)
    for body in vp["bodies"]:
        body.set_facecolor("#1D5B8A")
        body.set_edgecolor("#000000")
        body.set_linewidth(0.85)
        body.set_alpha(0.92)

    for idx, vals in enumerate(datasets):
        med = float(np.median(vals))
        q1, q3 = np.percentile(vals, [25, 75])
        ax.plot([idx - 0.19, idx + 0.19], [med, med], color="#000000", lw=1.35, zorder=4)
        ax.plot([idx - 0.11, idx + 0.11], [q1, q1], color="#000000", lw=0.75, ls="--", zorder=3)
        ax.plot([idx - 0.11, idx + 0.11], [q3, q3], color="#000000", lw=0.75, ls="--", zorder=3)
        ax.scatter(
            np.full(len(vals), idx),
            vals,
            s=10,
            color="#0B2545",
            edgecolors="#FFFFFF",
            linewidths=0.35,
            alpha=0.85,
            zorder=5,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(order, rotation=45, ha="right", rotation_mode="anchor", fontsize=8.0)
    ax.set_ylabel("Top 100 Recall", fontsize=9.0)
    ax.set_ylim(0.0, 0.34)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3])
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.1)
        ax.spines[sp].set_color("#000000")
    ax.tick_params(direction="out", width=1.0, length=4.0, colors="#000000")

    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 3b (Top-100 marker recall violins).")
    parser.add_argument(
        "--input",
        type=Path,
        default=SOURCE_DATA_DIR / "fig3" / "fig3bc_top100_recall.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig3" / "fig3b_top100_recall.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig3b(args.input, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
