#!/usr/bin/env python3
"""Reproduce Supplementary Figure S17a-f: Fixed K vs. Adaptive-1000 recall for 6 common Pancreas types."""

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

MODEL_PALETTE = {
    "CellPLM": "#4E79A7", "scMuLan": "#F28E2B", "Geneformer": "#E15759", "scGPT": "#76B7B2",
    "SCimilarity": "#59A14F", "UCE": "#EDC948", "scFoundation": "#B07AA1", "scVI": "#FF9DA7",
    "LDVAE": "#9C755F", "PCA": "#BAB0AC", "CellBlast": "#2E7D6F",
}


def plot_s17af(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.4)
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 5.8), dpi=300)
    specs = [
        ("alpha", "a", [50, 100, 200, 500, 1000, 2000]), ("beta", "b", [50, 100, 200, 500, 1000]),
        ("ductal", "c", [50, 100, 200, 500, 1000]), ("acinar", "d", [50, 100, 200, 500, 1000]),
        ("delta", "e", [50, 100, 200, 500, 1000]), ("gamma", "f", [50, 100, 200, 500, 1000]),
    ]
    for ax, (ct, letter, ks) in zip(axes.flat, specs):
        sub_f = df[(df["celltype"] == ct) & (df["mode"] == "Fixed")]
        sub_a = df[(df["celltype"] == ct) & (df["mode"] == "Adaptive-1000")]
        x_pos = np.arange(len(ks), dtype=float)
        for m, col in MODEL_PALETTE.items():
            sm = sub_f[sub_f["method"] == m].set_index("K")
            ax.plot(x_pos, [float(sm.loc[k, "recall"]) if k in sm.index else np.nan for k in ks], color=col, lw=0.95, alpha=0.55, zorder=2)
        ax.plot(x_pos, [float(sub_f[sub_f["K"] == k]["recall"].mean()) for k in ks], color="#1F5A8A", marker="o", ms=4.0, lw=2.1, mec="#FFFFFF", mew=0.45, zorder=4)
        if not sub_a.empty:
            ax.axhline(float(sub_a["recall"].mean()), color="#7B2CBF", ls="--", lw=1.6, zorder=3)
        ax.set_xticks(x_pos); ax.set_xticklabels([str(k) for k in ks], fontsize=6.8)
        ax.set_xlabel("Fixed neighborhood size K", fontsize=7.2); ax.set_ylabel("Marker recall", fontsize=7.2)
        ax.set_ylim(0.0, max(0.45, float(sub_f["recall"].max()) * 1.12))
        ax.set_title(ct, fontsize=8.4, fontweight="bold", loc="left", pad=5)
        ax.text(-0.18, 1.05, letter, transform=ax.transAxes, fontsize=9.2, fontweight="bold", va="bottom", ha="left")
        ax.grid(axis="y", ls=":", alpha=0.35)

    fig.legend(
        handles=[Line2D([0], [0], color="#1F5A8A", marker="o", lw=2.0, ms=4.5, label="Fixed-K mean"), Line2D([0], [0], color="#7B2CBF", lw=1.6, ls="--", label="Adaptive-1000 mean (w = 10)")],
        loc="upper center", bbox_to_anchor=(0.52, 0.935), ncol=2, frameon=False, fontsize=7.8,
    )
    fig.legend(
        handles=[Line2D([0], [0], color=col, lw=1.2, label=m) for m, col in MODEL_PALETTE.items()],
        loc="lower center", bbox_to_anchor=(0.52, 0.01), ncol=6, frameon=False, fontsize=6.9,
    )
    fig.suptitle("Supplementary Figure 17a–f: Fixed vs. Adaptive-1000 Recall for 6 Common Pancreas Cell Types", fontsize=9.8, fontweight="bold", y=0.985)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.84, bottom=0.16, wspace=0.26, hspace=0.46)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S17a-f.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s17af_common_curves.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s17af_common_curves.pdf")
    args = p.parse_args()
    print("Saved", plot_s17af(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
