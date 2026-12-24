#!/usr/bin/env python3
"""Reproduce Supplementary Figure S14: Robustness to downstream classifier choices.

Reads ``results/source_data/supp/supp_s14_classifiers_postfix.csv`` (PBMC-Ding,
Arterial-Aorta, and Cerebellum-dev across 4 downstream evaluation choices: FAISS Top-50
Vote, Multinomial Logistic Regression, MLP, and Nearest-Class-Prototype, incorporating
R2 Major Comment #2 post-fix scVI and LDVAE embeddings) and renders grouped accuracy bars
plus pairwise Spearman rank-correlation heatmaps across classifiers.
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

DATASETS = ["PBMC-Ding", "Arterial-Aorta", "Cerebellum-dev"]
CLASSIFIERS = ["FAISS Top-50 Vote", "Multinomial Logistic", "MLP", "Prototype"]
CLF_SHORT = ["FAISS-50", "LogReg", "MLP", "Proto"]
CLF_COLORS = ["#2B5B84", "#4A90C2", "#2D8A68", "#D98A4E"]


def plot_s14(input_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    df = pd.read_csv(input_csv)
    fig, axes = plt.subplots(3, 2, figsize=(10.4, 8.2), dpi=300, gridspec_kw={"width_ratios": [3.2, 1.0]})

    for r, ds in enumerate(DATASETS):
        sub = df[df["dataset"] == ds]
        piv = sub.pivot(index="method", columns="classifier", values="accuracy")
        order = piv["FAISS Top-50 Vote"].sort_values(ascending=False).index.tolist()
        piv = piv.loc[order, CLASSIFIERS]

        ax_b, ax_h = axes[r, 0], axes[r, 1]
        x = np.arange(len(order))
        w = 0.19
        for idx, (clf, short, col) in enumerate(zip(CLASSIFIERS, CLF_SHORT, CLF_COLORS)):
            ax_b.bar(x + (idx - 1.5) * w, piv[clf].to_numpy(dtype=float), width=w, color=col, edgecolor="#1F2933", linewidth=0.35, label=short)
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(order, rotation=30, ha="right", fontsize=6.8)
        ax_b.set_ylim(0, 1.05)
        ax_b.set_ylabel("Accuracy", fontsize=7.8)
        ax_b.set_title(ds, fontsize=8.8, fontweight="bold")
        ax_b.grid(axis="y", linestyle=":", alpha=0.35)
        if r == 0:
            ax_b.legend(ncol=4, loc="upper right", frameon=False, fontsize=6.8)

        n = len(CLASSIFIERS)
        corr = np.ones((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                if i != j:
                    corr[i, j] = float(spearmanr(piv[CLASSIFIERS[i]], piv[CLASSIFIERS[j]]).statistic)
        ax_h.imshow(corr, cmap="Blues", vmin=0.4, vmax=1.0)
        for i in range(n):
            for j in range(n):
                v = corr[i, j]
                ax_h.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.2, color="white" if v > 0.78 else "#111827")
        ax_h.set_xticks(range(n))
        ax_h.set_yticks(range(n))
        ax_h.set_xticklabels(CLF_SHORT, rotation=32, ha="right", fontsize=6.3)
        ax_h.set_yticklabels(CLF_SHORT, fontsize=6.3)
        ax_h.set_title("Rank ρ", fontsize=7.5)

    fig.suptitle("Supplementary Figure 14: Robustness to Downstream Classifier Choices (R2 Post-Fix)", fontsize=9.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.22, hspace=0.48, top=0.92, bottom=0.10, left=0.07, right=0.97)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figure S14.")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s14_classifiers_postfix.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s14_downstream_classifiers.pdf")
    args = parser.parse_args()
    print("Saved", plot_s14(args.input, args.out))


if __name__ == "__main__":
    main()
