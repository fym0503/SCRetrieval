#!/usr/bin/env python3
"""Reproduce Supplementary Figures S11, S12, and S13: Sensitivity to retrieval depth K.

Reads ``results/source_data/supp/supp_s11_s13_k_sensitivity_postfix.csv`` (PBMC-Ding,
Arterial-Aorta, and Cerebellum-dev evaluated at K = 10, 20, 30, 50, 100 using R1-corrected
metrics and R2 Major Comment #2 post-fix traditional-method outputs) and renders:
  - Left 3 rows: Grouped bars for Accuracy, Diversity, and Fairness across K
  - Right 3 rows: Pairwise Spearman rank-correlation heatmaps across K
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

KS = [10, 20, 30, 50, 100]
K_COLORS = ["#DCE8F5", "#A9CBE8", "#6EA4D6", "#3575B5", "#18467A"]
SPECS = [
    ("S11", "PBMC-Ding", "supp_s11_pbmc_k_sensitivity.pdf"),
    ("S12", "Arterial-Aorta", "supp_s12_aorta_k_sensitivity.pdf"),
    ("S13", "Cerebellum-dev", "supp_s13_cerebellum_k_sensitivity.pdf"),
]
CATS = [
    ("accuracy", "Retrieval Accuracy"),
    ("diversity", "Retrieval Diversity"),
    ("fairness", "Retrieval Fairness"),
]


def plot_dataset(df: pd.DataFrame, key: str, dataset: str, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    sub = df[df["dataset"] == dataset].copy()
    fig, axes = plt.subplots(3, 2, figsize=(10.2, 8.0), dpi=300, gridspec_kw={"width_ratios": [3.3, 1.0]})

    for r, (col, label) in enumerate(CATS):
        ax_bar, ax_hm = axes[r, 0], axes[r, 1]
        piv = sub.pivot(index="method", columns="k", values=col)
        order = piv[50].sort_values(ascending=False).index.tolist()
        piv = piv.loc[order, KS]

        x = np.arange(len(order))
        w = 0.155
        for idx, (k, color) in enumerate(zip(KS, K_COLORS)):
            offset = (idx - 2) * w
            ax_bar.bar(x + offset, piv[k].to_numpy(dtype=float), width=w, color=color, edgecolor="#1F2933", linewidth=0.35, label=f"K={k}")
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(order, rotation=32, ha="right", fontsize=6.8)
        ax_bar.set_ylim(0, 1.05)
        ax_bar.set_ylabel(label, fontsize=8.0)
        ax_bar.grid(axis="y", linestyle=":", alpha=0.4)
        if r == 0:
            ax_bar.legend(ncol=5, loc="upper right", frameon=False, fontsize=6.8)

        # Pairwise Spearman across K
        corr = np.ones((len(KS), len(KS)), dtype=float)
        for i, k1 in enumerate(KS):
            for j, k2 in enumerate(KS):
                if i != j:
                    corr[i, j] = float(spearmanr(piv[k1], piv[k2]).statistic)
        im = ax_hm.imshow(corr, cmap="Blues", vmin=0.75, vmax=1.0)
        for i in range(len(KS)):
            for j in range(len(KS)):
                v = corr[i, j]
                ax_hm.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.0, color="white" if v > 0.90 else "#111827")
        ax_hm.set_xticks(range(len(KS)))
        ax_hm.set_yticks(range(len(KS)))
        ax_hm.set_xticklabels([str(k) for k in KS], fontsize=6.5)
        ax_hm.set_yticklabels([str(k) for k in KS], fontsize=6.5)
        ax_hm.set_title("Rank ρ across K", fontsize=7.5)

    fig.suptitle(f"Supplementary Figure {key[1:]}: Sensitivity to Retrieval Depth K on {dataset} (R2 Post-Fix)", fontsize=9.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.22, hspace=0.45, top=0.92, bottom=0.10, left=0.07, right=0.97)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figures S11, S12, and S13.")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s11_s13_k_sensitivity_postfix.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR / "supp")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    for key, ds, fname in SPECS:
        out = plot_dataset(df, key, ds, args.out_dir / fname)
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
