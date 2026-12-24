#!/usr/bin/env python3
"""Reproduce Supplementary Figure S17: Fixed vs. adaptive neighborhoods for common-cell markers in Pancreas.

Reads:
  - ``results/source_data/supp/supp_s17af_common_curves.csv``
  - ``results/source_data/supp/supp_s17gl_scatter.csv``
  - ``results/source_data/supp/supp_s17gl_spearman.csv``

Renders a 4 x 3 layout:
  - Panels a-f: Marker recall across fixed neighborhood sizes K in {50, 100, 200, 500, 1000}
    (+ 2000 for alpha) vs. Adaptive-1000 (w=10) horizontal mean line across 6 common cell types
    (alpha, beta, ductal, acinar, delta, gamma) and 11 embedding models
  - Panels g-l: Top-K Average Accuracy vs. Marker Recall scatters at K = 50, 100, 200, 500,
    1000, and 2000 (alpha) with exact Spearman rho across all 11 models
"""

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
    "CellPLM": "#4E79A7",
    "scMuLan": "#F28E2B",
    "Geneformer": "#E15759",
    "scGPT": "#76B7B2",
    "SCimilarity": "#59A14F",
    "UCE": "#EDC948",
    "scFoundation": "#B07AA1",
    "scVI": "#FF9DA7",
    "LDVAE": "#9C755F",
    "PCA": "#BAB0AC",
    "CellBlast": "#2E7D6F",
}
MODELS_11 = list(MODEL_PALETTE.keys())


def plot_s17(df_curves: pd.DataFrame, df_scat: pd.DataFrame, df_rho: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.2)
    fig, axes = plt.subplots(4, 3, figsize=(10.2, 10.6), dpi=300)

    # Panels a-f: 6 common Pancreas cell types
    ct_specs = [
        ("alpha", "a", [50, 100, 200, 500, 1000, 2000]),
        ("beta", "b", [50, 100, 200, 500, 1000]),
        ("ductal", "c", [50, 100, 200, 500, 1000]),
        ("acinar", "d", [50, 100, 200, 500, 1000]),
        ("delta", "e", [50, 100, 200, 500, 1000]),
        ("gamma", "f", [50, 100, 200, 500, 1000]),
    ]

    for idx, (ct, letter, ks) in enumerate(ct_specs):
        ax = axes[idx // 3, idx % 3]
        sub_fix = df_curves[(df_curves["celltype"] == ct) & (df_curves["mode"] == "Fixed")]
        sub_adp = df_curves[(df_curves["celltype"] == ct) & (df_curves["mode"] == "Adaptive-1000")]
        x_pos = np.arange(len(ks), dtype=float)

        for m in MODELS_11:
            sm = sub_fix[sub_fix["method"] == m].set_index("K")
            ys = [float(sm.loc[k, "recall"]) if k in sm.index else np.nan for k in ks]
            ax.plot(x_pos, ys, color=MODEL_PALETTE[m], linewidth=0.95, alpha=0.55, zorder=2)

        # Thick blue equal-weight mean across the 11 models
        mean_fix = [float(sub_fix[sub_fix["K"] == k]["recall"].mean()) for k in ks]
        ax.plot(
            x_pos, mean_fix, color="#1F5A8A", marker="o", markersize=4.0,
            linewidth=2.1, markeredgecolor="#FFFFFF", markeredgewidth=0.45, zorder=4,
        )
        if not sub_adp.empty:
            adp_mean = float(sub_adp["recall"].mean())
            ax.axhline(adp_mean, color="#7B2CBF", linestyle="--", linewidth=1.6, zorder=3)

        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(k) for k in ks], fontsize=6.8)
        ax.set_xlabel("Fixed neighborhood size K", fontsize=7.2)
        ax.set_ylabel("Marker recall", fontsize=7.2)
        ymax = max(0.45, float(sub_fix["recall"].max()) * 1.12)
        ax.set_ylim(0.0, ymax)
        ax.set_title(ct, fontsize=8.4, fontweight="bold", loc="left", pad=5)
        ax.text(-0.18, 1.05, letter, transform=ax.transAxes, fontsize=9.2, fontweight="bold", va="bottom", ha="left")
        ax.grid(axis="y", linestyle=":", alpha=0.35)

    # Panels g-l: Top-K Average Accuracy vs Marker Recall scatters
    rho_map = df_rho.set_index("K")["spearman_rho"].to_dict()
    scat_specs = [
        (50, "g", "K = 50"),
        (100, "h", "K = 100"),
        (200, "i", "K = 200"),
        (500, "j", "K = 500"),
        (1000, "k", "K = 1,000"),
        (2000, "l", "K = 2,000 (alpha)"),
    ]
    for idx, (K, letter, title) in enumerate(scat_specs):
        ax = axes[2 + idx // 3, idx % 3]
        sub = df_scat[df_scat["K"] == K]
        colors = [MODEL_PALETTE.get(m, "#64748B") for m in sub["method"]]
        ax.scatter(
            sub["top_k_acc"].to_numpy(dtype=float),
            sub["recall"].to_numpy(dtype=float),
            c=colors, s=7.5, alpha=0.42, edgecolors="none", rasterized=True, zorder=2,
        )
        rho = float(rho_map.get(K, np.nan))
        ax.text(
            0.04, 0.92, f"Spearman ρ = {rho:.3f}",
            transform=ax.transAxes, fontsize=7.0, fontweight="bold", va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", lw=0.5, alpha=0.9),
        )
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0.0, 0.5, 1.0])
        ymax = max(0.35, float(sub["recall"].max()) * 1.12) if not sub.empty else 0.75
        ax.set_ylim(-0.02, ymax)
        ax.set_xlabel("Top-K Average Accuracy", fontsize=7.2)
        ax.set_ylabel("Marker recall", fontsize=7.2)
        ax.set_title(title, fontsize=8.4, fontweight="bold", loc="left", pad=5)
        ax.text(-0.18, 1.05, letter, transform=ax.transAxes, fontsize=9.2, fontweight="bold", va="bottom", ha="left")
        ax.grid(True, linestyle=":", alpha=0.32)

    # Bottom legend for means + 11 models
    mean_handles = [
        Line2D([0], [0], color="#1F5A8A", marker="o", lw=2.0, markersize=4.5, label="Fixed-K mean"),
        Line2D([0], [0], color="#7B2CBF", lw=1.6, ls="--", label="Adaptive-1000 mean (w = 10)"),
    ]
    model_handles = [
        Line2D([0], [0], color=MODEL_PALETTE[m], marker="o", lw=1.2, markersize=4.2, label=m)
        for m in MODELS_11
    ]
    fig.legend(handles=mean_handles, loc="upper center", bbox_to_anchor=(0.52, 0.954), ncol=2, frameon=False, fontsize=7.8)
    fig.legend(handles=model_handles, loc="lower center", bbox_to_anchor=(0.52, 0.008), ncol=6, frameon=False, fontsize=6.9, columnspacing=1.0)
    fig.suptitle(
        "Supplementary Figure 17: Fixed vs. Adaptive Neighborhoods for Common-Cell Marker Recovery in Pancreas",
        fontsize=10.2, fontweight="bold", y=0.986,
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.902, bottom=0.088, wspace=0.26, hspace=0.46)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figure S17.")
    parser.add_argument("--curves-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s17af_common_curves.csv")
    parser.add_argument("--scatter-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s17gl_scatter.csv")
    parser.add_argument("--rho-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s17gl_spearman.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s17_fixed_adaptive_common.pdf")
    args = parser.parse_args()
    print("Saved", plot_s17(pd.read_csv(args.curves_csv), pd.read_csv(args.scatter_csv), pd.read_csv(args.rho_csv), args.out))


if __name__ == "__main__":
    main()
