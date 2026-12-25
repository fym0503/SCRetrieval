#!/usr/bin/env python3
"""Reproduce Main Figure 4c: Novel cell state detection AUROC across 4 datasets.

Reads ``results/source_data/fig4/fig4c_{PBMC,COVID,Pancreas,Ionocyte}_auroc.csv``
and plots horizontal boxplots sorted bottom-to-top by mean AUROC (highest at bottom,
matching Manuscript Figure 4c).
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

DATASETS = [
    ("PBMC", "PBMC Dataset", (0.0, 1.02)),
    ("COVID", "COVID Dataset", (0.2, 1.02)),
    ("Pancreas", "Pancreas Dataset", (0.0, 1.02)),
    ("Ionocyte", "Ionocyte Dataset", (0.0, 1.02)),
]


def plot_fig4c(data_dir: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.8)
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2), dpi=300)

    for ax, (tag, title, xlim) in zip(axes.flat, DATASETS):
        csv_path = data_dir / f"fig4c_{tag}_auroc.csv"
        df = pd.read_csv(csv_path, index_col=0)
        means = df.mean(axis=0).sort_values(ascending=False)
        # Highest mean at bottom (y=0) -> lowest at top (matching Manuscript Fig 4c)
        order = means.index.tolist()
        vals_list = [df[m].dropna().to_numpy(dtype=float) for m in order]

        bp = ax.boxplot(
            vals_list,
            positions=np.arange(len(order)),
            vert=False,
            widths=0.62,
            whis=(0, 100),
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#111111", "linewidth": 1.0},
            whiskerprops={"color": "#222222", "linewidth": 0.75},
            capprops={"color": "#222222", "linewidth": 0.75},
            boxprops={"edgecolor": "#222222", "linewidth": 0.75},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("#4A82BA")
            patch.set_alpha(0.85)

        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(order, fontsize=7.2)
        ax.set_xlim(*xlim)
        ax.set_xlabel("AUROC Score", fontsize=8.0)
        ax.set_title(title, fontsize=8.8, pad=4)
        ax.grid(axis="x", linestyle=":", linewidth=0.45, color="#CBD5E1", alpha=0.8)
        ax.set_axisbelow(True)

    fig.tight_layout(w_pad=1.6, h_pad=1.3)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 4c (4-dataset AUROC boxplots).")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=SOURCE_DATA_DIR / "fig4",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig4" / "fig4c_auroc_benchmarks.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig4c(args.data_dir, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
