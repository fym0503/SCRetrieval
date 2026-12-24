#!/usr/bin/env python3
"""Reproduce Supplementary Figure S33: 12 Methods x 9 PBMC-Ding Protocols Across 5 Accuracy Metrics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

METRICS = ["MAP", "MRR", "NDCG", "AvgAcc", "VoteAcc"]


def plot_s33(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.2)
    fig, axes = plt.subplots(1, 5, figsize=(13.5, 4.4), dpi=300, sharey=True)
    prot_order = df.groupby("Protocol")["Value"].mean().sort_values(ascending=False).index.tolist()
    meth_order = df.groupby("Method")["Value"].mean().sort_values(ascending=False).index.tolist()
    im = None
    for ax, m in zip(axes, METRICS):
        piv = df[df["Metric"] == m].pivot(index="Method", columns="Protocol", values="Value").loc[meth_order, prot_order]
        im = ax.imshow(piv.to_numpy(float), cmap="YlGnBu", vmin=0.2, vmax=1.0, aspect="auto")
        for r in range(piv.shape[0]):
            for c in range(piv.shape[1]):
                v = piv.iloc[r, c]
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=4.8, color="white" if v > 0.72 else "#111827")
        ax.set_xticks(range(len(prot_order))); ax.set_xticklabels(prot_order, rotation=45, ha="right", fontsize=5.8)
        ax.set_title(m, fontsize=8.5, fontweight="bold")
    axes[0].set_yticks(range(len(meth_order))); axes[0].set_yticklabels(meth_order, fontsize=7.2)
    fig.suptitle("Supplementary Figure 33: Method Performance Across PBMC-Ding Sequencing Protocols (R1-Synced)", fontsize=9.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.08, top=0.88, bottom=0.28, left=0.09, right=0.91)
    fig.colorbar(im, cax=fig.add_axes([0.925, 0.28, 0.013, 0.60])).set_label("Score", fontsize=7.5)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S33.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s33_protocol_methods_5metrics.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s33_protocol_5metrics.pdf")
    args = p.parse_args()
    print("Saved", plot_s33(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
