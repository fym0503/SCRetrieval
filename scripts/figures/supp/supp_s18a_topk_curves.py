#!/usr/bin/env python3
"""Reproduce Supplementary Figure S18a: PBMC Top-K marker recall curves across K = 100..300."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, FM_METHODS, SOURCE_DATA_DIR, apply_nature_style, save_figure

METHOD_COLORS = {
    "UCE": "#1F5A8A", "SCimilarity": "#2E7D6F", "CellFishing.jl": "#D97724", "scMuLan": "#4E79A7",
    "scFoundation": "#7B2CBF", "Geneformer": "#B83A2D", "CellBlast": "#C4732A", "scGPT": "#3A86FF",
    "CellPLM": "#0096C7", "LDVAE": "#8D6E63", "scVI": "#5C6BC0", "PCA": "#78909C", "Random": "#9E9E9E",
}


def plot_s18a(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.8)
    fig, ax = plt.subplots(figsize=(8.8, 4.2), dpi=300)
    ks = sorted(df["k_genes"].unique().tolist())
    order = df[df["k_genes"] == ks[0]].groupby("method")["recall"].mean().sort_values(ascending=False).index.tolist()

    for m in order:
        sub_m = df[df["method"] == m].groupby("k_genes")["recall"].mean()
        ls = "--" if m == "Random" else ("-" if m in FM_METHODS else "-.")
        lw = 1.75 if m in ("UCE", "SCimilarity", "CellFishing.jl") else 1.2
        ax.plot(ks, [float(sub_m.loc[k]) for k in ks], marker="o", ms=4.5, lw=lw, ls=ls, color=METHOD_COLORS.get(m, "#64748B"), label=m)

    ax.set_xticks(ks)
    ax.set_xlabel("Top-K differential genes evaluated (K)", fontsize=8.2)
    ax.set_ylabel("Mean Marker Recall (9 PBMC platforms)", fontsize=8.2)
    ax.set_title("Supplementary Figure 18a: Top-K Ground-Truth Marker Recall Across K = 100 to 300", fontsize=9.4, fontweight="bold", loc="left", pad=8)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=7.2, title="Method (K=100 rank)", title_fontsize=7.4)
    fig.subplots_adjust(left=0.09, right=0.80, top=0.89, bottom=0.14)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S18a.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s18_s19_pbmc_topk_metrics.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s18a_topk_curves.pdf")
    args = p.parse_args()
    print("Saved", plot_s18a(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
