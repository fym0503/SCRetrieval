#!/usr/bin/env python3
"""Reproduce Supplementary Figure S4: Spearman correlations among the 5 retrieval-accuracy metrics.

Reads ``results/source_data/supp/supp_s01_s03_all21_metrics_postfix.csv`` (R2 post-fix)
and plots the 2 x 4 grid of 6 x 6 Spearman rank correlation matrices across all 12 methods
(VoteAcc, AvgAcc, MAP, nDCG, MRR, and Accuracy Composite) for all 8 core benchmarks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

DATASETS = [
    "PBMC-Ding", "Pancreas", "Tabula", "Cerebellum-dev",
    "Muscle-Aging", "Arterial-Aorta", "Arterial-RCA", "Limb-Embryo",
]
METRICS = [
    ("Top-K Vote Accuracy", "VoteAcc"),
    ("Top-K Average Accuracy", "AvgAcc"),
    ("Mean Average Precision (MAP)", "MAP"),
    ("Normalized Discounted Cumulative Gain (nDCG)", "nDCG"),
    ("Mean Reciprocal Rank (MRR)", "MRR"),
]


def plot_s04(input_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    df = pd.read_csv(input_csv)
    fig, axes = plt.subplots(2, 4, figsize=(11.2, 5.6), dpi=300)
    labels = [s for _, s in METRICS] + ["Composite"]

    im = None
    for ax, ds in zip(axes.flat, DATASETS):
        sub = df[df["dataset"] == ds].copy()
        cols = [c for c, _ in METRICS]
        mat_raw = sub[cols].to_numpy(dtype=float)
        comp = mat_raw.mean(axis=1, keepdims=True)
        arr = np.hstack([mat_raw, comp])
        n = arr.shape[1]
        corr = np.ones((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                if i != j:
                    corr[i, j] = float(spearmanr(arr[:, i], arr[:, j]).statistic)
        im = ax.imshow(corr, cmap="RdBu_r", vmin=0.5, vmax=1.0)
        for i in range(n):
            for j in range(n):
                v = corr[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.0, color="white" if v > 0.88 or v < 0.6 else "#111827")
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=6.5)
        ax.set_yticklabels(labels, fontsize=6.5)
        ax.set_title(ds, fontsize=8.5, fontweight="bold", pad=4)

    fig.suptitle("Supplementary Figure 4: Correlations Among Retrieval-Accuracy Metrics (R2 Post-Fix)", fontsize=10.0, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.38, hspace=0.45, top=0.90, bottom=0.14, left=0.07, right=0.89)
    cax = fig.add_axes([0.91, 0.16, 0.015, 0.72])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Spearman ρ (n = 12 methods)", fontsize=7.8)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figure S4.")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s01_s03_all21_metrics_postfix.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s04_metric_correlations.pdf")
    args = parser.parse_args()
    out = plot_s04(args.input, args.out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
