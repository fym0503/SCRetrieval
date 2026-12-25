#!/usr/bin/env python3
"""Reproduce Supplementary Figure S28: SCimilarity fixed-ratio (10%) vs. adaptive threshold examples."""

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

CASE_ORDER = [
    ("PBMC_scimilarity_001", "a", "PBMC  B cell"),
    ("Ionocyte_scimilarity_002", "b", "Ionocyte  ionocyte"),
    ("Pancreas_scimilarity_006", "c", "Pancreas  ductal"),
    ("COVID_scimilarity_004", "d", "COVID  Neu_c4-RSAD2"),
]


def plot_s28(cases_df: pd.DataFrame, cells_df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    fig, axes = plt.subplots(4, 2, figsize=(8.8, 9.2), dpi=300)

    for r, (eid, letter, title) in enumerate(CASE_ORDER):
        sub_cells = cells_df[cells_df["experiment_id"] == eid].sort_values("rank")
        ranks = sub_cells["rank"].to_numpy(float)
        scores = sub_cells["score"].to_numpy(float)
        is_novel = (
            sub_cells["is_novel"].astype(bool).to_numpy()
            if "is_novel" in sub_cells.columns
            else (sub_cells["group"].astype(str).str.lower() == "novel").to_numpy()
        )
        n_total = len(ranks)

        for c, (mode, col_title) in enumerate([("fixed_ratio", "Fixed ratio (10%)"), ("adaptive", "Adaptive threshold")]):
            ax = axes[r, c]
            row = cases_df[(cases_df["experiment_id"] == eid) & (cases_df["method"] == mode)].iloc[0]
            thr = float(row["threshold"])
            n_below = int(row["n_below_threshold"])
            frac_pct = float(row["fraction_below_threshold"]) * 100.0
            cut_rank = n_total - n_below + 0.5

            ax.axvspan(cut_rank, n_total + 1, color="#EFEFF7", alpha=0.85, zorder=0)
            ax.scatter(ranks[~is_novel], scores[~is_novel], s=2.2, color="#2B6CB0", alpha=0.82, edgecolors="none", rasterized=True, zorder=2)
            ax.scatter(ranks[is_novel], scores[is_novel], s=2.6, color="#D97724", alpha=0.88, edgecolors="none", rasterized=True, zorder=3)
            ax.axhline(thr, color="#7B2CBF", ls="--", lw=1.0, zorder=4)
            ax.axvline(cut_rank, color="#94A3B8", ls=":", lw=0.9, zorder=4)

            ymin = min(float(np.min(scores)), thr)
            ymax = max(float(np.max(scores)), thr)
            pad = max((ymax - ymin) * 0.10, 0.01)
            ax.set_ylim(ymin - pad * 1.4, ymax + pad * 0.8)
            ax.set_xlim(0, n_total * 1.03)
            ax.text(
                0.03, 0.06,
                f"P {float(row['precision']):.3f}  R {float(row['recall']):.3f}  F1 {float(row['f1']):.3f}\nPredicted novel {frac_pct:.1f}%",
                transform=ax.transAxes, fontsize=6.6, va="bottom", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", lw=0.45, alpha=0.90),
            )
            ax.set_ylabel("Top-1 similarity", fontsize=7.2)
            ax.set_xlabel("Cell rank (high to low score)", fontsize=7.0)
            ax.grid(axis="y", ls=":", alpha=0.30)

            if r == 0:
                ax.set_title(col_title, fontsize=8.8, fontweight="bold", pad=12)
            if c == 0:
                ax.text(-0.15, 1.06, f"{letter}   {title}", transform=ax.transAxes, fontsize=8.4, fontweight="bold", va="bottom", ha="left")

    handles = [
        Line2D([0], [0], marker="o", color="w", mfc="#2B6CB0", ms=5.0, label="Known"),
        Line2D([0], [0], marker="o", color="w", mfc="#D97724", ms=5.0, label="Novel"),
        Line2D([0], [0], color="#7B2CBF", ls="--", lw=1.2, label="Threshold"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.945), ncol=3, frameon=False, fontsize=7.8)
    fig.suptitle("Supplementary Figure 28: Fixed-Ratio (10%) vs. Local-Window Adaptive Threshold Examples", fontsize=9.8, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.895, bottom=0.055, wspace=0.26, hspace=0.52)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S28 (adaptive novel-cell examples).")
    p.add_argument("--cases-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s28_adaptive_cases.csv")
    p.add_argument("--cells-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s28_ranked_cells.csv.gz")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s28_adaptive_examples.pdf")
    args = p.parse_args()
    print("Saved", plot_s28(pd.read_csv(args.cases_csv), pd.read_csv(args.cells_csv), args.out))


if __name__ == "__main__":
    main()
