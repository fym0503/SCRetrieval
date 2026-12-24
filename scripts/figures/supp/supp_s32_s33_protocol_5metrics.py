#!/usr/bin/env python3
"""Reproduce Supplementary Figures S32 and S33: PBMC-Ding 9-protocol benchmarking.

Reads R1-corrected protocol tables:
  - ``results/source_data/supp/supp_s32_protocol_effect_sizes.csv``
  - ``results/source_data/supp/supp_s33_protocol_methods_5metrics.csv``
and renders:
  - S32: FM vs. TM Cohen's d effect sizes across 9 sequencing protocols for all 5 metrics
  - S33: 12 methods x 9 sequencing protocols heatmaps across all 5 accuracy metrics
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

METRICS = ["MAP", "MRR", "NDCG", "AvgAcc", "VoteAcc"]


def plot_s32(csv_path: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.8)
    df = pd.read_csv(csv_path).sort_values("Mean_Effect_Size", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
    y = np.arange(len(df))
    colors = ["#2B5B84", "#4A90C2", "#2D8A68", "#D98A4E", "#8B5A9B"]
    h = 0.14
    for idx, (m, c) in enumerate(zip(METRICS, colors)):
        ax.barh(y + (idx - 2) * h, df[m].to_numpy(dtype=float), height=h, color=c, label=m, alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(df["Protocol"], fontsize=7.5)
    ax.set_xlabel("FM − TM Cohen's d Effect Size (R1-Corrected nDCG)")
    ax.set_title("Supplementary Figure 32: Sequencing-Protocol FM vs. TM Effect Sizes (PBMC-Ding)", fontsize=9.0, fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.legend(loc="lower right", frameon=False, fontsize=7.2)
    fig.tight_layout()
    return save_figure(fig, out_path)


def plot_s33(csv_path: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.2)
    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 4.4), dpi=300, sharey=True)
    im = None
    prot_order = (
        df.groupby("Protocol")["Value"].mean().sort_values(ascending=False).index.tolist()
    )
    meth_order = (
        df.groupby("Method")["Value"].mean().sort_values(ascending=False).index.tolist()
    )

    for ax, m in zip(axes, METRICS):
        piv = df[df["Metric"] == m].pivot(index="Method", columns="Protocol", values="Value").loc[meth_order, prot_order]
        im = ax.imshow(piv.to_numpy(dtype=float), cmap="YlGnBu", vmin=0.2, vmax=1.0, aspect="auto")
        for r in range(piv.shape[0]):
            for c in range(piv.shape[1]):
                v = piv.iloc[r, c]
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=4.8, color="white" if v > 0.72 else "#111827")
        ax.set_xticks(range(len(prot_order)))
        ax.set_xticklabels(prot_order, rotation=45, ha="right", fontsize=5.8)
        ax.set_title(m, fontsize=8.5, fontweight="bold")

    axes[0].set_yticks(range(len(meth_order)))
    axes[0].set_yticklabels(meth_order, fontsize=7.2)
    fig.suptitle("Supplementary Figure 33: Method Performance Across PBMC-Ding Sequencing Protocols (R1-Synced)", fontsize=9.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.08, top=0.88, bottom=0.28, left=0.09, right=0.91)
    cax = fig.add_axes([0.925, 0.28, 0.013, 0.60])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Score", fontsize=7.5)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figures S32 and S33.")
    parser.add_argument("--s32-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s32_protocol_effect_sizes.csv")
    parser.add_argument("--s33-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s33_protocol_methods_5metrics.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR / "supp")
    args = parser.parse_args()
    print("Saved", plot_s32(args.s32_csv, args.out_dir / "supp_s32_protocol_effect_sizes.pdf"))
    print("Saved", plot_s33(args.s33_csv, args.out_dir / "supp_s33_protocol_5metrics.pdf"))


if __name__ == "__main__":
    main()
