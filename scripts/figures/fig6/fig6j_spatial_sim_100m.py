#!/usr/bin/env python3
"""Reproduce Main Figure 6j: Spatial similarity map on ADHC1 vs. Integrated 100M Atlas.

Supports either a pre-computed coordinate+similarity CSV (``--coords-csv`` with columns
``center_x, center_y, distance``) or raw inputs (``--h5ad X5704ADHC.h5ad`` and
``--distances-npy retrieval_output_50m.npy``) from the benchmark data archive.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, apply_nature_style, save_figure


def _compute_from_raw(h5ad: Path, distances_npy: Path) -> pd.DataFrame:
    import scanpy as sc

    adata = sc.read_h5ad(h5ad)
    distances = np.load(distances_npy)
    if distances.ndim == 2:
        distances = distances.mean(axis=1)
    out = adata.obs[["center_x", "center_y"]].copy().reset_index(drop=True)
    out["distance"] = distances
    return out


def plot_fig6j(coords_df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    valid = coords_df.dropna(subset=["distance"])
    lo, hi = np.percentile(valid["distance"].to_numpy(dtype=float), [2.5, 97.5])
    sub = valid[(valid["distance"] >= lo) & (valid["distance"] <= hi)]

    fig, ax = plt.subplots(figsize=(4.4, 3.8), dpi=300)
    sc = ax.scatter(
        sub["center_x"].to_numpy(dtype=float),
        sub["center_y"].to_numpy(dtype=float),
        c=sub["distance"].to_numpy(dtype=float),
        cmap="RdYlBu_r",
        s=1.2,
        linewidths=0,
        rasterized=True,
    )
    ax.set_aspect("equal")
    ax.axis("off")
    cb = fig.colorbar(sc, ax=ax, shrink=0.78, pad=0.02)
    cb.ax.tick_params(labelsize=7.5)
    ax.set_title("SCimilarity\nReference: Integrated 100M Atlas", fontsize=8.6, pad=4)
    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 6j (ADHC1 spatial similarity, 100M atlas).")
    parser.add_argument("--coords-csv", type=Path, default=None, help="Precomputed center_x,center_y,distance CSV.")
    parser.add_argument("--h5ad", type=Path, default=Path("in_house_data/shared_data/X5704ADHC.h5ad"))
    parser.add_argument("--distances-npy", type=Path, default=Path("in_house_data/shared_data/retrieval_output_50m.npy"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "fig6" / "fig6j_spatial_sim_100m.pdf")
    args = parser.parse_args()

    if args.coords_csv is not None:
        df = pd.read_csv(args.coords_csv)
    else:
        for p in [args.h5ad, args.distances_npy]:
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing raw input for Fig 6j: {p}\n"
                    "Provide --coords-csv or download the 100M Atlas retrieval output from Zenodo."
                )
        df = _compute_from_raw(args.h5ad, args.distances_npy)
    saved = plot_fig6j(df, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
