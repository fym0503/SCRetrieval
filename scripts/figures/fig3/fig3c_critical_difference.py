#!/usr/bin/env python3
"""Reproduce Main Figure 3c: Critical difference diagram for marker gene recovery.

Reads ``results/source_data/fig3/fig3bc_top100_recall.csv``, performs the Friedman test
followed by the Conover-Friedman post-hoc test (implemented purely with ``scipy.stats``
so no optional third-party posthoc library is required), and renders the critical
difference diagram matching Manuscript Figure 3c.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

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


def conover_friedman_pvalues(matrix_blocks_by_groups: np.ndarray) -> np.ndarray:
    """Two-sided Conover-Friedman post-hoc p-value matrix matching scikit-posthocs."""
    n_blocks, k = matrix_blocks_by_groups.shape
    ranks = np.apply_along_axis(stats.rankdata, 1, matrix_blocks_by_groups)
    rank_sums = ranks.sum(axis=0)

    a1 = np.sum(ranks ** 2)
    c1 = n_blocks * k * (k + 1) ** 2 / 4.0
    t1_num = (k - 1) * np.sum((rank_sums - n_blocks * (k + 1) / 2.0) ** 2)
    t1_den = a1 - c1
    t1 = t1_num / t1_den if t1_den > 0 else 0.0

    df = (n_blocks - 1) * (k - 1)
    denom = np.sqrt(2.0 * n_blocks * (a1 - c1) * (1.0 - t1 / (n_blocks * (k - 1))) / max(df, 1))
    pmat = np.ones((k, k), dtype=float)
    for i in range(k):
        for j in range(i + 1, k):
            t_stat = abs(rank_sums[i] - rank_sums[j]) / max(denom, 1e-12)
            pval = float(2.0 * stats.t.sf(t_stat, df))
            pmat[i, j] = pmat[j, i] = min(pval, 1.0)
    return pmat


def find_maximal_cliques(order: list[int], pmat: np.ndarray, alpha: float = 0.05) -> list[tuple[int, int]]:
    """Find maximal contiguous non-significant spans along the sorted rank order."""
    m = len(order)
    spans: list[tuple[int, int]] = []
    for i in range(m):
        for j in range(m - 1, i, -1):
            all_ns = all(pmat[order[a], order[b]] >= alpha for a in range(i, j + 1) for b in range(a + 1, j + 1))
            if all_ns:
                if not any(si <= i and sj >= j for si, sj in spans):
                    spans.append((i, j))
                break
    return spans


def plot_fig3c(input_csv: Path, out_path: Path, alpha: float = 0.05) -> Path:
    apply_nature_style(base_font=8.0)
    df = pd.read_csv(input_csv)
    if "Unnamed: 0.1" in df.columns:
        df = df.drop(columns=["Unnamed: 0.1"])
    idx_col = "Unnamed: 0" if "Unnamed: 0" in df.columns else df.columns[0]
    df = df.set_index(idx_col)
    if "Row_Sum" in df.columns:
        df = df.drop(columns=["Row_Sum"])
    df.index = [NAME_MAP.get(str(m), str(m)) for m in df.index]

    # blocks (platforms) x groups (methods)
    mat = df.T.astype(float)
    methods = list(mat.columns)
    vals = mat.to_numpy()
    stat, p_friedman = stats.friedmanchisquare(*[vals[:, i] for i in range(vals.shape[1])])
    pmat = conover_friedman_pvalues(vals)

    # Percentile ranks matching original cd_diagram_covid.py (`rank(pct=True)`)
    pct_ranks = mat.rank(axis=1, pct=True).mean(axis=0)
    sorted_idx = np.argsort(pct_ranks.to_numpy())
    sorted_methods = [methods[i] for i in sorted_idx]
    sorted_scores = [float(pct_ranks.iloc[i]) for i in sorted_idx]

    cliques = find_maximal_cliques(list(sorted_idx), pmat, alpha=alpha)

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    xmin = max(0.05, min(sorted_scores) - 0.08)
    xmax = min(1.0, max(sorted_scores) + 0.08)

    # Top horizontal axis line
    ax.plot([xmin, xmax], [0, 0], color="#111111", lw=1.0)
    for tick in [0.2, 0.4, 0.6, 0.8]:
        if xmin <= tick <= xmax:
            ax.plot([tick, tick], [0, 0.14], color="#111111", lw=0.8)
            ax.text(tick, 0.24, f"{tick:.1f}", ha="center", va="bottom", fontsize=7.8)

    # Color cycle matching original CD diagram readability
    palette = plt.cm.tab10(np.linspace(0, 1, 10))
    n = len(sorted_methods)
    mid = n // 2  # left side: lower ranks; right side: higher ranks

    # Left labels (lowest scores at top -> towards center)
    for k_i in range(mid):
        score = sorted_scores[k_i]
        y = -(k_i + 1) * 0.45 - 0.65
        col = palette[k_i % len(palette)]
        ax.scatter([score], [0], color=col, s=16, zorder=5)
        ax.plot([score, score, xmin - 0.02], [0, y, y], color=col, lw=1.0)
        ax.text(xmin - 0.03, y, f"{sorted_methods[k_i]}", ha="right", va="center", fontsize=7.6, color=col)

    # Right labels (highest scores at top -> towards center)
    for k_i in range(n - 1, mid - 1, -1):
        rank_from_top = (n - 1) - k_i
        score = sorted_scores[k_i]
        y = -(rank_from_top + 1) * 0.45 - 0.65
        col = palette[(k_i + 2) % len(palette)]
        ax.scatter([score], [0], color=col, s=16, zorder=5)
        ax.plot([score, score, xmax + 0.02], [0, y, y], color=col, lw=1.0)
        ax.text(xmax + 0.03, y, f"{sorted_methods[k_i]}", ha="left", va="center", fontsize=7.6, color=col)

    # Crossbars for statistically indistinguishable groups
    for c_i, (lo, hi) in enumerate(cliques):
        y_bar = -0.25 - c_i * 0.22
        ax.plot([sorted_scores[lo], sorted_scores[hi]], [y_bar, y_bar], color="#111111", lw=1.6, solid_capstyle="butt")

    ax.set_xlim(xmin - 0.28, xmax + 0.30)
    ax.set_ylim(-(max(mid, n - mid) + 1) * 0.45 - 0.9, 0.55)
    ax.axis("off")
    ax.set_title(f"Marker Recovery Critical Difference (Friedman p = {p_friedman:.2e})", fontsize=8.5, pad=4)

    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 3c (Critical Difference diagram).")
    parser.add_argument(
        "--input",
        type=Path,
        default=SOURCE_DATA_DIR / "fig3" / "fig3bc_top100_recall.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig3" / "fig3c_critical_difference.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig3c(args.input, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
