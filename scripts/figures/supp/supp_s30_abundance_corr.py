#!/usr/bin/env python3
"""Reproduce Supplementary Figure S30: 5-Metric Cell-Type Abundance vs. Retrieval Accuracy Correlations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

METRICS = ["MAP", "Vote Acc", "Avg Acc", "nDCG", "MRR"]


def plot_s30(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    fig, axes = plt.subplots(5, 1, figsize=(8.4, 10.5), dpi=300)
    for ax, metric in zip(axes, METRICS):
        sub = df[df["metric"] == metric]
        order = sub.groupby("method")["pearson_r"].median().sort_values(ascending=True).index.tolist()
        data = [sub[sub["method"] == m]["pearson_r"].dropna().to_numpy(float) for m in order]
        pos = np.arange(len(order))
        vp = ax.violinplot(data, positions=pos, widths=0.68, showmeans=False, showmedians=True, showextrema=False)
        for body in vp["bodies"]:
            body.set_facecolor("#89B4D8"); body.set_edgecolor("#2B5B84"); body.set_alpha(0.65)
        vp["cmedians"].set_color("#111827")
        for i, vals in enumerate(data):
            ax.scatter(np.full_like(vals, i, dtype=float) + np.linspace(-0.12, 0.12, len(vals)), vals, s=11, color="#1F4E79", alpha=0.85, zorder=4)
        ax.axhline(0.0, color="#6B7280", ls="--", lw=0.75)
        ax.set_xticks(pos); ax.set_xticklabels(order, rotation=24, ha="right", fontsize=6.8)
        ax.set_ylim(-0.75, 1.05); ax.set_ylabel(f"{metric}\nPearson r", fontsize=7.5); ax.grid(axis="y", ls=":", alpha=0.35)
    fig.suptitle("Supplementary Figure 30: Cell-Type Abundance vs. Retrieval Accuracy (5 Metrics, R2 Post-Fix)", fontsize=9.8, fontweight="bold", y=0.99)
    fig.subplots_adjust(hspace=0.58, top=0.95, bottom=0.06, left=0.10, right=0.98)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S30.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s30_abundance_5metrics_corr.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s30_abundance_5metrics_corr.pdf")
    args = p.parse_args()
    print("Saved", plot_s30(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
