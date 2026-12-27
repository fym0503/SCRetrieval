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
    ("PBMC", "PBMC-Ding Dataset", (0.0, 1.02)),
    ("COVID", "COVID Dataset", (0.0, 1.02)),
    ("Pancreas", "Pancreas Dataset", (0.0, 1.02)),
    ("Ionocyte", "Ionocyte Dataset", (0.0, 1.02)),
]


def _prism_box_stats(vals: np.ndarray) -> dict[str, float]:
    """Compute GraphPad Prism Weibull (Type 6) box-and-whisker quartiles."""
    arr = np.asarray(vals, dtype=float)
    q1, med, q3 = np.percentile(arr, [25.0, 50.0, 75.0], method="weibull")
    return {
        "med": float(med),
        "q1": float(q1),
        "q3": float(q3),
        "whislo": float(np.min(arr)),
        "whishi": float(np.max(arr)),
    }


def plot_fig4c(data_dir: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.8)
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), dpi=300)

    for ax, (tag, title, xlim) in zip(axes.flat, DATASETS):
        csv_path = data_dir / f"fig4c_{tag}_auroc.csv"
        df = pd.read_csv(csv_path, index_col=0)
        means = df.mean(axis=0).sort_values(ascending=False)
        # Highest mean at bottom (y=0) -> lowest at top (matching Manuscript Fig 4c)
        order = means.index.tolist()
        stats = [_prism_box_stats(df[m].dropna().to_numpy(dtype=float)) for m in order]

        bp = ax.bxp(
            stats,
            positions=np.arange(len(order)),
            vert=False,
            widths=0.60,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#000000", "linewidth": 1.15},
            whiskerprops={"color": "#000000", "linewidth": 0.90},
            capprops={"color": "#000000", "linewidth": 0.90},
            boxprops={"edgecolor": "#000000", "linewidth": 0.90},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("#2F78B5")
            patch.set_alpha(0.90)

        # Overlaid per-unit dots matching Prism 1:1 corrected panel
        for idx, m in enumerate(order):
            pts = df[m].dropna().to_numpy(dtype=float)
            ax.scatter(
                pts,
                np.full(len(pts), idx, dtype=float),
                s=7.5,
                facecolor="#FFFFFF",
                edgecolor="#111827",
                linewidth=0.45,
                alpha=0.82,
                zorder=5,
            )

        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(order, fontsize=7.2)
        ax.set_xlim(*xlim)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("AUROC Score", fontsize=8.0)
        ax.set_title(title, fontsize=8.8, fontweight="normal", pad=4)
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
