#!/usr/bin/env python3
"""Reproduce Main Figure 5b: Rare / Medium / Abundant TM vs. FM retrieval violins.

Reads ``results/source_data/fig5/fig5b_abundance_tertiles_map.csv`` (or ``--metric nDCG``
for ``fig5b_abundance_tertiles_ndcg.csv``), runs two-sided Mann-Whitney U tests with
Benjamini-Hochberg FDR correction across abundance tertiles, and renders side-by-side
TM vs. FM violin plots matching Manuscript Figure 5b.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure


def bh_adjust(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    qvals = np.empty(n, dtype=float)
    running = 1.0
    for rank_rev in range(n - 1, -1, -1):
        idx = order[rank_rev]
        val = pvals[idx] * n / (rank_rev + 1)
        running = min(running, val)
        qvals[idx] = min(running, 1.0)
    return qvals.tolist()


def plot_fig5b(input_csv: Path, out_path: Path, metric_col: str = "MAP") -> Path:
    apply_nature_style(base_font=8.2)
    df = pd.read_csv(input_csv)
    categories = ["Rare", "Medium", "Abundant"]

    raw_p = []
    for cat in categories:
        tm = df.loc[(df["abundance"] == cat) & (df["model_group"] == "TM"), metric_col].dropna().to_numpy(dtype=float)
        fm = df.loc[(df["abundance"] == cat) & (df["model_group"] == "FM"), metric_col].dropna().to_numpy(dtype=float)
        _, p = mannwhitneyu(fm, tm, alternative="two-sided")
        raw_p.append(float(p))
    qvals = bh_adjust(raw_p)

    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=300)
    base_x = np.arange(len(categories)) * 1.15
    offset = 0.21
    col_tm = "#A6C2DC"
    col_fm = "#2F6F9F"

    for i, cat in enumerate(categories):
        for grp, dx, col in [("TM", -offset, col_tm), ("FM", +offset, col_fm)]:
            vals = df.loc[(df["abundance"] == cat) & (df["model_group"] == grp), metric_col].dropna().to_numpy(dtype=float)
            pos = base_x[i] + dx
            vp = ax.violinplot([vals], positions=[pos], widths=0.35, showextrema=False, showmedians=False)
            for body in vp["bodies"]:
                body.set_facecolor(col)
                body.set_edgecolor("#111111")
                body.set_linewidth(0.65)
                body.set_alpha(0.90)
            med = float(np.median(vals))
            ax.plot([pos - 0.11, pos + 0.11], [med, med], color="#111111", lw=1.2, zorder=4)
            ax.scatter(np.full(len(vals), pos), vals, s=3.5, color="#1E293B", alpha=0.45, linewidths=0, zorder=3)

        # Significance bracket
        y_top = 1.07 + (0.11 if i == 1 else 0.0)
        x0, x1 = base_x[i] - offset, base_x[i] + offset
        ax.plot([x0, x0, x1, x1], [y_top - 0.03, y_top, y_top, y_top - 0.03], color="#111111", lw=0.8)
        q_str = "q < 0.001" if qvals[i] < 0.001 else f"q = {qvals[i]:.3f}"
        ax.text((x0 + x1) / 2.0, y_top + 0.02, q_str, ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(base_x)
    ax.set_xticklabels(categories, fontsize=8.4)
    ax.set_ylabel(metric_col, fontsize=8.8)
    ax.set_ylim(0.0, 1.28)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.legend(
        handles=[
            Patch(facecolor=col_tm, edgecolor="#111111", lw=0.6, label="TM"),
            Patch(facecolor=col_fm, edgecolor="#111111", lw=0.6, label="FM"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=2,
        frameon=False,
        fontsize=8.0,
    )
    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 5b (abundance tertile TM vs FM violins).")
    parser.add_argument("--metric", choices=["MAP", "nDCG"], default="MAP")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig5" / "fig5b_abundance_tertiles.pdf",
    )
    args = parser.parse_args()
    default_csv = (
        SOURCE_DATA_DIR / "fig5" / "fig5b_abundance_tertiles_map.csv"
        if args.metric == "MAP"
        else SOURCE_DATA_DIR / "fig5" / "fig5b_abundance_tertiles_ndcg.csv"
    )
    saved = plot_fig5b(args.input or default_csv, args.out, metric_col=args.metric)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
