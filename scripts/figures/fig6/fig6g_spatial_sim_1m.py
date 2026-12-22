#!/usr/bin/env python3
"""Reproduce Main Figure 6g: Spatial similarity map on ADHC1 vs. Focused AD Atlas (SCimilarity).

Supports either a pre-computed coordinate+similarity CSV (``--coords-csv`` with columns
``center_x, center_y, average_similarity``) or raw inputs (``--h5ad X5704ADHC.h5ad``,
``--ref-h5ad combined_reference.h5ad``, ``--index-csv``, ``--query-emb``, ``--ref-emb``)
from the benchmark data archive.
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


def _compute_from_raw(h5ad: Path, ref_h5ad: Path, index_csv: Path, query_emb: Path, ref_emb: Path) -> pd.DataFrame:
    import anndata
    import scanpy as sc
    from sklearn.metrics.pairwise import cosine_similarity

    adata = sc.read_h5ad(h5ad)
    adata_ref = anndata.read_h5ad(ref_h5ad, backed="r")
    healthy_ref = set(np.where(adata_ref.obs["Disease"].to_numpy() == "NO")[0])

    idx_df = pd.read_csv(index_csv)
    q_emb = np.load(query_emb)
    r_emb = np.load(ref_emb)
    concat = np.concatenate([q_emb, r_emb], axis=0)
    q_len = len(q_emb)

    queries = idx_df["Query"].to_numpy(dtype=int)
    res_cols = [f"Result-{j}" for j in range(1, 51)]
    ref_indices = idx_df[res_cols].to_numpy()
    avg_sim = np.full(len(queries), np.nan, dtype=float)

    for i in range(len(queries)):
        valid = ref_indices[i][~pd.isna(ref_indices[i])].astype(int) - q_len
        healthy = [r for r in valid if r in healthy_ref]
        if not healthy:
            continue
        sims = cosine_similarity(concat[queries[i] : queries[i] + 1], concat[np.array(healthy) + q_len])[0]
        avg_sim[i] = float(np.mean(sims))

    out = adata.obs[["center_x", "center_y"]].copy().reset_index(drop=True)
    out["average_similarity"] = avg_sim
    return out


def plot_fig6g(coords_df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    valid = coords_df.dropna(subset=["average_similarity"])
    lo, hi = np.percentile(valid["average_similarity"].to_numpy(dtype=float), [2.5, 97.5])
    sub = valid[(valid["average_similarity"] >= lo) & (valid["average_similarity"] <= hi)]

    fig, ax = plt.subplots(figsize=(4.4, 3.8), dpi=300)
    sc = ax.scatter(
        sub["center_x"].to_numpy(dtype=float),
        sub["center_y"].to_numpy(dtype=float),
        c=sub["average_similarity"].to_numpy(dtype=float),
        cmap="RdYlBu_r",
        s=1.2,
        linewidths=0,
        rasterized=True,
    )
    ax.set_aspect("equal")
    ax.axis("off")
    cb = fig.colorbar(sc, ax=ax, shrink=0.78, pad=0.02)
    cb.ax.tick_params(labelsize=7.5)
    ax.set_title("SCimilarity\nReference: Focused AD Atlas", fontsize=8.6, pad=4)
    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 6g (ADHC1 spatial similarity, 1M AD atlas).")
    parser.add_argument("--coords-csv", type=Path, default=None, help="Precomputed center_x,center_y,average_similarity CSV.")
    parser.add_argument("--h5ad", type=Path, default=Path("in_house_data/shared_data/X5704ADHC.h5ad"))
    parser.add_argument("--ref-h5ad", type=Path, default=Path("in_house_data/shared_data/combined_reference.h5ad"))
    parser.add_argument("--index-csv", type=Path, default=Path("in_house_data/shared_data/st_reference/scimilarity/index.csv"))
    parser.add_argument("--query-emb", type=Path, default=Path("in_house_data/shared_data/st_in_house_embedding/scimilarity/embeds.npy"))
    parser.add_argument("--ref-emb", type=Path, default=Path("in_house_data/shared_data/reference_embedding/scimilarity/embeds.npy"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "fig6" / "fig6g_spatial_sim_1m.pdf")
    args = parser.parse_args()

    if args.coords_csv is not None:
        df = pd.read_csv(args.coords_csv)
    else:
        for p in [args.h5ad, args.ref_h5ad, args.index_csv, args.query_emb, args.ref_emb]:
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing raw input for Fig 6g: {p}\n"
                    "Provide --coords-csv or download the Focused AD Atlas spatial bundle from Zenodo."
                )
        df = _compute_from_raw(args.h5ad, args.ref_h5ad, args.index_csv, args.query_emb, args.ref_emb)
    saved = plot_fig6g(df, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
