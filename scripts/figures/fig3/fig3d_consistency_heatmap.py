#!/usr/bin/env python3
"""Reproduce Main Figure 3d: Dual-triangle DEG & Marker overlap Jaccard heatmap.

Reads ``results/source_data/fig3/fig3d_deg_overlap.csv`` (lower triangle) and
``results/source_data/fig3/fig3d_marker_overlap.csv`` (upper triangle) and combines them
into a single 12 x 12 publication-grade dual-triangle heatmap matching Manuscript Figure 3d.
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
    "cellblast": "CellBlast",
    "cellplm": "CellPLM",
    "geneformer": "Geneformer",
    "pca": "PCA",
    "scgpt": "scGPT",
    "scimilarity": "SCimilarity",
    "scMulan": "scMuLan",
    "uce": "UCE",
    "scfoundation": "scFoundation",
    "scvi": "scVI",
    "linearscvi": "LDVAE",
    "cellfishing": "CellFishing.jl",
}

METHOD_ORDER = [
    "SCimilarity",
    "scGPT",
    "scFoundation",
    "UCE",
    "scMuLan",
    "CellPLM",
    "Geneformer",
    "CellFishing.jl",
    "CellBlast",
    "scVI",
    "LDVAE",
    "PCA",
]


def load_overlap(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, index_col=0)
    df.index = [NAME_MAP.get(str(x), str(x)) for x in df.index]
    df.columns = [NAME_MAP.get(str(x), str(x)) for x in df.columns]
    return df.loc[METHOD_ORDER, METHOD_ORDER].astype(float)


def plot_fig3d(deg_csv: Path, marker_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    deg = load_overlap(deg_csv).to_numpy()
    mrk = load_overlap(marker_csv).to_numpy()
    n = len(METHOD_ORDER)

    # Combine into dual-triangle matrix with empty diagonal
    combined = np.full((n, n), np.nan, dtype=float)
    for i in range(n):
        for j in range(n):
            if i > j:
                combined[i, j] = deg[i, j]
            elif i < j:
                combined[i, j] = mrk[i, j]

    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=300)
    cmap = plt.cm.Blues.copy()
    cmap.set_bad(color="#FFFFFF")
    vmin = float(np.nanmin(combined))
    vmax = float(np.nanmax(combined))
    im = ax.imshow(combined, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal")

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            val = combined[i, j]
            txt_col = "#FFFFFF" if (val - vmin) / max(vmax - vmin, 1e-6) > 0.62 else "#111111"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6.4, color=txt_col)

    # Diagonal separator and ticks on all 4 edges (left/bottom = DEG, top/right = Marker)
    ax.plot([-0.5, n - 0.5], [-0.5, n - 0.5], color="#FFFFFF", lw=2.2)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(METHOD_ORDER, rotation=90, fontsize=7.6)
    ax.set_yticklabels(METHOD_ORDER, fontsize=7.6)
    ax.tick_params(axis="x", bottom=True, top=True, labelbottom=True, labeltop=True, length=0)
    ax.tick_params(axis="y", left=True, right=True, labelleft=True, labelright=True, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)

    cb = fig.colorbar(im, ax=ax, shrink=0.58, pad=0.18, aspect=20)
    cb.set_label("Jaccard index", fontsize=8.0)
    cb.ax.tick_params(labelsize=7.2)

    fig.suptitle("DEG (lower-left)  /  Marker (upper-right)", fontsize=9.0, fontweight="normal", y=0.992)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 3d (DEG & Marker overlap heatmap).")
    parser.add_argument(
        "--deg-csv",
        type=Path,
        default=SOURCE_DATA_DIR / "fig3" / "fig3d_deg_overlap.csv",
    )
    parser.add_argument(
        "--marker-csv",
        type=Path,
        default=SOURCE_DATA_DIR / "fig3" / "fig3d_marker_overlap.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig3" / "fig3d_consistency_heatmap.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig3d(args.deg_csv, args.marker_csv, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
