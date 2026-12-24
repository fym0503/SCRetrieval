#!/usr/bin/env python3
"""Reproduce Supplementary Figure S15g-l: Marker recovery across cell-type diversity (1-4 types, N = 200)."""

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

COLOR_FIXED, COLOR_CLUSTER = "#1F5A8A", "#D97724"
X_VALS = [1, 2, 3, 4]


def plot_s15gl(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.6)
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.6), dpi=300)
    metrics = [("recall", "Marker recall"), ("precision", "Marker precision"), ("f1", "Marker F1")]
    rows = [("PBMC", "PBMC · 200 query cells", ["g", "h", "i"]), ("Pancreas", "Pancreas · 200 query cells", ["j", "k", "l"])]
    rng = np.random.default_rng(1)
    x_pos = np.arange(len(X_VALS), dtype=float)

    for r, (ds, rtitle, letters) in enumerate(rows):
        sub_ds = df[df["dataset"] == ds]
        for c, (mcol, mlabel) in enumerate(metrics):
            ax = axes[r, c]
            ymax = 0.0
            for approach, col, mk, off in [("Fixed Top50", COLOR_FIXED, "o", -0.08), ("Query clustering", COLOR_CLUSTER, "s", 0.08)]:
                sub_a = sub_ds[sub_ds["approach"] == approach]
                means = []
                for xi, xv in zip(x_pos, X_VALS):
                    vals = sub_a[sub_a["n_celltypes"] == xv][mcol].to_numpy(float)
                    if len(vals):
                        ax.scatter(np.full(len(vals), xi + off) + rng.uniform(-0.06, 0.06, len(vals)), vals, s=11, color=col, alpha=0.28, edgecolors="none", zorder=2)
                        means.append(float(np.mean(vals)))
                        ymax = max(ymax, float(np.max(vals)))
                    else:
                        means.append(np.nan)
                ax.plot(x_pos + off * 0.35, means, color=col, marker=mk, ms=4.4, lw=1.8, mec="#FFFFFF", mew=0.5, zorder=4)
            ax.set_xticks(x_pos); ax.set_xticklabels([str(v) for v in X_VALS], fontsize=7.0)
            ax.set_xlabel("Number of cell types", fontsize=7.4); ax.set_ylabel(mlabel, fontsize=7.4)
            ax.set_ylim(-0.008, max(0.24 if mcol == "recall" else 0.18, np.ceil(ymax * 20.0) / 20.0 + 0.02))
            ax.grid(axis="y", ls=":", alpha=0.35)
            ax.text(-0.20, 1.06, letters[c], transform=ax.transAxes, fontsize=9.2, fontweight="bold", va="bottom", ha="left")
            if c == 0:
                ax.set_title(rtitle, fontsize=8.4, fontweight="bold", loc="left", pad=6)

    handles = [
        Line2D([0], [0], color=COLOR_FIXED, marker="o", lw=1.8, ms=5, label="Fixed Top50 retrieval"),
        Line2D([0], [0], color=COLOR_CLUSTER, marker="s", lw=1.8, ms=5, label="Query clustering (Leiden res=1.0)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.925), ncol=2, frameon=False, fontsize=8.2)
    fig.suptitle("Supplementary Figure 15g–l: Marker Recovery Across Cell-Type Diversity (1–4 Types, N = 200)", fontsize=10.0, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.83, bottom=0.10, wspace=0.28, hspace=0.45)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S15g-l.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s15_celltype_div.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s15gl_celltype_div.pdf")
    args = p.parse_args()
    print("Saved", plot_s15gl(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
