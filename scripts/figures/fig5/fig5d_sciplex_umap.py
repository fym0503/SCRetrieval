#!/usr/bin/env python3
"""Reproduce Main Figure 5d: In vitro sci-Plex3 perturbation UMAP (SCimilarity).

Reads ``sciplex3_pp_hvgenes_scFM_resplit.h5ad`` and ``sciplex3_scimilarity.npy`` (available
from the Zenodo benchmark archive), computes PCA-30 -> UMAP-2D, and colors cells by the
top 10 drug perturbation conditions (or ``--color-by pathway``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, apply_nature_style, save_figure


def plot_fig5d(h5ad_path: Path, emb_path: Path, out_path: Path, color_by: str = "condition") -> Path:
    import scanpy as sc
    from sklearn.decomposition import PCA
    from umap import UMAP

    apply_nature_style(base_font=8.0)
    if not h5ad_path.exists() or not emb_path.exists():
        raise FileNotFoundError(
            f"sci-Plex3 inputs missing (h5ad={h5ad_path}, emb={emb_path}).\n"
            "Download sciplex3_pp_hvgenes_scFM_resplit.h5ad and sciplex3_scimilarity.npy "
            "from the benchmark Zenodo record and pass --h5ad and --embeddings."
        )

    adata = sc.read_h5ad(h5ad_path)
    embeddings = np.load(emb_path)
    if embeddings.shape[1] > 30:
        embeddings = PCA(n_components=30, random_state=42).fit_transform(embeddings)
    coords = UMAP(n_components=2, random_state=42).fit_transform(embeddings)
    adata.obsm["X_umap"] = coords

    top_vals = adata.obs[color_by].value_counts().head(10).index
    sub = adata[adata.obs[color_by].isin(top_vals)].copy()

    fig, ax = plt.subplots(figsize=(4.8, 3.8), dpi=300)
    sc.pl.umap(sub, color=color_by, ax=ax, show=False, legend_loc="right margin", s=6)
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("In Vitro Cell Line Data (SCimilarity)", fontsize=8.8)
    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 5d (sci-Plex3 SCimilarity UMAP).")
    parser.add_argument("--h5ad", type=Path, default=Path("data/sciplex3_pp_hvgenes_scFM_resplit.h5ad"))
    parser.add_argument("--embeddings", type=Path, default=Path("data/sciplex3_scimilarity.npy"))
    parser.add_argument("--color-by", choices=["condition", "pathway"], default="condition")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig5" / "fig5d_sciplex_umap.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig5d(args.h5ad, args.embeddings, args.out, color_by=args.color_by)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
