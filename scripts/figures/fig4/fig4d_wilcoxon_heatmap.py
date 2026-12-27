#!/usr/bin/env python3
"""Reproduce Main Figure 4d: Dual-triangle Wilcoxon signed-rank arrow heatmap.

Reads ``results/source_data/fig4/fig4d_{PBMC,Pancreas}_{p_raw_matrix,symbols_matrix}.csv``
and combines the PBMC (lower-left triangle) and Pancreas (upper-right triangle) pairwise
Wilcoxon signed-rank significance tests into one clean dual-triangle heatmap matching
Manuscript Figure 4d.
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


def _clean_symbol(val: object, is_upper: bool) -> str:
    if pd.isna(val):
        return ""
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return ""
    return s


def plot_fig4d(data_dir: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    pbmc_p = pd.read_csv(data_dir / "fig4d_PBMC_p_raw_matrix.csv", index_col=0)
    pbmc_s = pd.read_csv(data_dir / "fig4d_PBMC_symbols_matrix.csv", index_col=0)
    panc_p = pd.read_csv(data_dir / "fig4d_Pancreas_p_raw_matrix.csv", index_col=0)
    panc_s = pd.read_csv(data_dir / "fig4d_Pancreas_symbols_matrix.csv", index_col=0)

    pbmc_order = list(pbmc_p.index)
    panc_order = list(panc_p.index)
    n = len(pbmc_order)

    # Display matrix colored by p-value (darker = smaller p-value, capped at 0.05)
    p_comb = np.full((n, n), np.nan, dtype=float)
    sym_comb = np.full((n, n), "", dtype=object)

    for i in range(n):
        for j in range(n):
            if i > j:  # lower triangle = PBMC
                val = float(pbmc_p.iloc[i, j])
                p_comb[i, j] = min(val, 0.055)
                sym_comb[i, j] = _clean_symbol(pbmc_s.iloc[i, j], is_upper=False)
            elif i < j:  # upper triangle = Pancreas
                val = float(panc_p.iloc[i, j])
                p_comb[i, j] = min(val, 0.055)
                sym_comb[i, j] = _clean_symbol(panc_s.iloc[i, j], is_upper=True)

    fig, ax = plt.subplots(figsize=(6.0, 5.5), dpi=300)
    cmap = plt.cm.Blues_r.copy()
    cmap.set_bad(color="#FFFFFF")
    im = ax.imshow(p_comb, cmap=cmap, vmin=0.0, vmax=0.055, aspect="equal")

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            sym = sym_comb[i, j]
            if not sym:
                continue
            txt_col = "#FFFFFF" if p_comb[i, j] < 0.015 else "#1E293B"
            ax.text(j, i, sym, ha="center", va="center", fontsize=6.4, color=txt_col)

    ax.plot([-0.5, n - 0.5], [-0.5, n - 0.5], color="#222222", lw=0.9)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(pbmc_order, rotation=90, fontsize=7.4)
    ax.set_yticklabels(pbmc_order, fontsize=7.4)

    # Secondary top/right axes for Pancreas ordering
    ax_top = ax.secondary_xaxis("top")
    ax_top.set_xticks(np.arange(n))
    ax_top.set_xticklabels(panc_order, rotation=90, fontsize=7.4)
    ax_top.tick_params(length=0)
    ax_right = ax.secondary_yaxis("right")
    ax_right.set_yticks(np.arange(n))
    ax_right.set_yticklabels(panc_order, fontsize=7.4)
    ax_right.tick_params(length=0)

    ax.tick_params(length=0)
    for sp in list(ax.spines.values()) + list(ax_top.spines.values()) + list(ax_right.spines.values()):
        sp.set_visible(False)

    cb = fig.colorbar(im, ax=ax, shrink=0.58, pad=0.18, aspect=20)
    cb.set_label(r"$P$-value", fontsize=8.2)
    cb.set_ticks([0.01, 0.02, 0.03, 0.04, 0.05])
    cb.ax.invert_yaxis()

    ax.set_title("PBMC-Ding (lower-left)  /  Pancreas (upper-right)", fontsize=8.8, fontweight="normal", pad=58)
    fig.text(
        0.47,
        0.01,
        "* P < 0.05, ** P < 0.01 (two-sided paired Wilcoxon); arrows point toward the higher-median method",
        ha="center",
        va="bottom",
        fontsize=6.5,
        color="#475569",
    )
    fig.tight_layout(rect=[0.0, 0.035, 1.0, 1.0])
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 4d (Wilcoxon arrow heatmap).")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=SOURCE_DATA_DIR / "fig4",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig4" / "fig4d_wilcoxon_heatmap.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig4d(args.data_dir, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
