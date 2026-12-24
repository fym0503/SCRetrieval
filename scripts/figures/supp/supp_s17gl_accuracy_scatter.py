#!/usr/bin/env python3
"""Reproduce Supplementary Figure S17g-l: Top-K Average Accuracy vs. Marker Recall scatters (Spearman ρ)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

MODEL_PALETTE = {
    "CellPLM": "#4E79A7", "scMuLan": "#F28E2B", "Geneformer": "#E15759", "scGPT": "#76B7B2",
    "SCimilarity": "#59A14F", "UCE": "#EDC948", "scFoundation": "#B07AA1", "scVI": "#FF9DA7",
    "LDVAE": "#9C755F", "PCA": "#BAB0AC", "CellBlast": "#2E7D6F",
}


def plot_s17gl(df_scat: pd.DataFrame, df_rho: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.4)
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 5.8), dpi=300)
    rho_map = df_rho.set_index("K")["spearman_rho"].to_dict()
    specs = [(50, "g", "K = 50"), (100, "h", "K = 100"), (200, "i", "K = 200"), (500, "j", "K = 500"), (1000, "k", "K = 1,000"), (2000, "l", "K = 2,000 (alpha)")]

    for ax, (K, letter, title) in zip(axes.flat, specs):
        sub = df_scat[df_scat["K"] == K]
        ax.scatter(
            sub["top_k_acc"].to_numpy(float), sub["recall"].to_numpy(float),
            c=[MODEL_PALETTE.get(m, "#64748B") for m in sub["method"]],
            s=8.0, alpha=0.42, edgecolors="none", rasterized=True, zorder=2,
        )
        ax.text(0.04, 0.92, f"Spearman ρ = {float(rho_map.get(K, np.nan)):.3f}", transform=ax.transAxes, fontsize=7.0, fontweight="bold", va="top", ha="left", bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", lw=0.5, alpha=0.9))
        ax.set_xlim(-0.03, 1.03); ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_ylim(-0.02, max(0.35, float(sub["recall"].max()) * 1.12) if not sub.empty else 0.75)
        ax.set_xlabel("Top-K Average Accuracy", fontsize=7.2); ax.set_ylabel("Marker recall", fontsize=7.2)
        ax.set_title(title, fontsize=8.4, fontweight="bold", loc="left", pad=5)
        ax.text(-0.18, 1.05, letter, transform=ax.transAxes, fontsize=9.2, fontweight="bold", va="bottom", ha="left")
        ax.grid(True, ls=":", alpha=0.32)

    fig.legend(
        handles=[Line2D([0], [0], marker="o", color="w", mfc=col, ms=5.0, label=m) for m, col in MODEL_PALETTE.items()],
        loc="lower center", bbox_to_anchor=(0.52, 0.01), ncol=6, frameon=False, fontsize=6.9,
    )
    fig.suptitle("Supplementary Figure 17g–l: Top-K Average Accuracy vs. Marker Recall Coupling in Pancreas", fontsize=9.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.88, bottom=0.16, wspace=0.26, hspace=0.46)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S17g-l.")
    p.add_argument("--scatter-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s17gl_scatter.csv")
    p.add_argument("--rho-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s17gl_spearman.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s17gl_accuracy_scatter.pdf")
    args = p.parse_args()
    print("Saved", plot_s17gl(pd.read_csv(args.scatter_csv), pd.read_csv(args.rho_csv), args.out))


if __name__ == "__main__":
    main()
