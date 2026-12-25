#!/usr/bin/env python3
"""Reproduce Extended Novel-Cell Benchmark (R19): Leave-one-type-out AUROC across Aorta, RCA, and Muscle-Aging."""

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
    ("Arterial-Aorta", "a  Aorta Dataset (6 types)"),
    ("Arterial-RCA", "b  RCA Dataset (6 types)"),
    ("Muscle-Aging", "c  Muscle-Aging Dataset (18 types)"),
]


def plot_r19(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.6)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.0), dpi=300)
    rng = np.random.default_rng(7)

    for ax, (ds, title) in zip(axes, DATASETS):
        sub = df[df["dataset"] == ds]
        order = sub.groupby("model")["auroc"].mean().sort_values(ascending=False).index.tolist()
        vals_list = [sub[sub["model"] == m]["auroc"].to_numpy(float) for m in order]

        bp = ax.boxplot(
            vals_list,
            positions=np.arange(len(order)),
            vert=False,
            widths=0.60,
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
        for yi, vals in enumerate(vals_list):
            ax.scatter(vals, np.full(len(vals), yi) + rng.uniform(-0.14, 0.14, len(vals)), s=7, color="#111111", alpha=0.72, edgecolors="none", zorder=4)

        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(order, fontsize=7.0)
        ax.set_xlim(0.0, 1.02)
        ax.set_xlabel("AUROC Score", fontsize=7.8)
        ax.set_title(title, fontsize=8.6, fontweight="bold", loc="left", pad=6)
        ax.grid(axis="x", ls=":", alpha=0.35)

    fig.suptitle("Extended Novel-Cell Detection Benchmark: Leave-One-Cell-Type-Out AUROC (360 Experiments)", fontsize=9.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.84, bottom=0.14, wspace=0.42)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Extended Novel-Cell Detection Benchmark (Aorta, RCA, Muscle-Aging).")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_r19_novel_extension_3ds.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_r19_novel_extension_3ds.pdf")
    args = p.parse_args()
    print("Saved", plot_r19(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
