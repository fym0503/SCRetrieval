#!/usr/bin/env python3
"""Reproduce Main Figure 6h: Novel Group vs. Other DEG volcano plot (ADHC1, SCimilarity).

Reads ``results/source_data/fig6/fig6h_novel_group_deg.csv`` (computed via Scanpy Wilcoxon
rank-sum test on X5704ADHC low-similarity spots vs. other spots) and renders the volcano
plot labeling the top AD-relevant upregulated genes (HSP90AA1, BIN1, CRYAB, CLDND1,
S100B, SOX8, CD74, WHRN, APP, PICALM, SCARB2, C10orf90, CLDN11, FBXO7).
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

HIGHLIGHT_GENES = [
    "HSP90AA1", "BIN1", "CRYAB", "CLDND1", "S100B", "SOX8",
    "CD74", "WHRN", "APP", "PICALM", "SCARB2", "C10orf90",
    "CLDN11", "FBXO7",
]


def _recompute_deg(h5ad_path: Path, low_sim_txt: Path) -> pd.DataFrame:
    import scanpy as sc

    adata = sc.read_h5ad(h5ad_path)
    low_idx = np.loadtxt(low_sim_txt, dtype=float).astype(int)
    adata.obs["similarity_group"] = "other"
    adata.obs.iloc[low_idx, adata.obs.columns.get_loc("similarity_group")] = "low_sim"
    sc.pp.normalize_total(adata, target_sum=1e3)
    sc.pp.log1p(adata)
    sc.tl.rank_genes_groups(adata, "similarity_group", method="wilcoxon", reference="other")
    res = adata.uns["rank_genes_groups"]
    df = pd.DataFrame(
        {
            "gene": res["names"]["low_sim"],
            "logFC": res["logfoldchanges"]["low_sim"],
            "score": res["scores"]["low_sim"],
            "pval_adj": res["pvals_adj"]["low_sim"],
        }
    )
    df["neg_log10_padj"] = -np.log10(np.clip(df["pval_adj"].to_numpy(dtype=float), 1e-300, 1.0))
    return df


def plot_fig6h(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=8.2)
    y_col = "neg_log10_padj" if "neg_log10_padj" in df.columns else "-log10(padj)"
    df = df.copy()
    df_up = df[(df["logFC"] > 0) & (df["pval_adj"] < 0.05)]
    df_bg = df[~((df["logFC"] > 0) & (df["pval_adj"] < 0.05))]

    fig, ax = plt.subplots(figsize=(3.8, 3.6), dpi=300)
    ax.scatter(df_bg["logFC"], df_bg[y_col], s=9, c="#CBD5E1", alpha=0.75, linewidths=0, zorder=1)
    ax.scatter(df_up["logFC"], df_up[y_col], s=14, c="#8FB8DE", alpha=0.92, linewidths=0, zorder=2)

    sub = df_up[df_up["gene"].isin(HIGHLIGHT_GENES)].copy()
    sub = sub[(sub["logFC"] >= 0.0) & (sub["logFC"] <= 2.0)].sort_values(y_col, ascending=False)

    # Deterministic non-overlapping label placement (zero adjustText dependency)
    placed: list[tuple[float, float]] = []
    for _, row in sub.iterrows():
        x, y = float(row["logFC"]), float(row[y_col])
        tx, ty = x + 0.04, y + 4.0
        for px, py in placed:
            if abs(tx - px) < 0.36 and abs(ty - py) < 16.0:
                ty = py - 17.5 if y < 290 else py
                if abs(ty - py) < 15.0:
                    tx = px + 0.38
        tx = min(tx, 1.72)
        ty = min(max(ty, 12.0), 312.0)
        placed.append((tx, ty))
        ax.annotate(
            str(row["gene"]),
            xy=(x, y),
            xytext=(tx, ty),
            fontsize=6.8,
            fontstyle="italic",
            color="#1F5A8A",
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#64748B", "lw": 0.45, "alpha": 0.7},
            zorder=5,
        )

    ax.set_xlim(0.0, 2.05)
    ax.set_ylim(0.0, 325.0)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_yticks([0, 50, 100, 150, 200, 250, 300])
    ax.set_xlabel("logFC", fontsize=8.8)
    ax.set_ylabel("-log p-value", fontsize=8.8)
    ax.set_title("Novel Group v.s. Other", fontsize=9.0, pad=5)
    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 6h (ADHC1 novel-group DEG volcano).")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "fig6" / "fig6h_novel_group_deg.csv")
    parser.add_argument("--h5ad", type=Path, default=None, help="Optional raw X5704ADHC.h5ad to recompute DEGs.")
    parser.add_argument("--low-sim-indices", type=Path, default=None, help="Optional low_sim_indices txt file.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "fig6" / "fig6h_novel_volcano.pdf")
    args = parser.parse_args()

    if args.h5ad is not None and args.low_sim_indices is not None:
        df = _recompute_deg(args.h5ad, args.low_sim_indices)
    else:
        df = pd.read_csv(args.input)
    saved = plot_fig6h(df, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
