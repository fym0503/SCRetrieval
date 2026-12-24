#!/usr/bin/env python3
"""Reproduce Supplementary Figure S20: Multi-Dataset CellMarker 2.0 Marker Recall (R2 Post-Fix)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure


def plot_s20(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    datasets = [d for d in ["Pancreas", "Arterial-RCA", "Arterial-Aorta", "Limb-Embryo"] if d in df["dataset"].unique()]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), dpi=300)
    for ax, ds in zip(axes.flat, datasets):
        sub = df[df["dataset"] == ds].sort_values("marker_recall", ascending=False).reset_index(drop=True)
        x = np.arange(len(sub))
        colors = ["#C0392B" if m == "Random" else ("#2B5B84" if g == "FM" else "#D98A4E") for m, g in zip(sub["method"], sub["group"])]
        ax.bar(x, sub["marker_recall"].to_numpy(float), color=colors, edgecolor="#1F2933", lw=0.4, alpha=0.86)
        ax.set_xticks(x); ax.set_xticklabels(sub["method"], rotation=38, ha="right", fontsize=6.6)
        ax.set_ylabel("Top-100 Marker Recall"); ax.set_title(ds, fontsize=8.8, fontweight="bold")
        ax.grid(axis="y", ls=":", alpha=0.35)
    fig.legend(
        handles=[Patch(fc="#2B5B84", ec="#1F2933", lw=0.4, label="Foundation Model (FM)"), Patch(fc="#D98A4E", ec="#1F2933", lw=0.4, label="Traditional Method (TM)"), Patch(fc="#C0392B", ec="#1F2933", lw=0.4, label="Random (100 genes)")],
        loc="upper center", bbox_to_anchor=(0.53, 0.945), ncol=3, frameon=False, fontsize=7.2,
    )
    fig.suptitle("Supplementary Figure 20: Marker Recovery Across Additional Datasets (R2 Post-Fix)", fontsize=9.8, fontweight="bold", y=0.985)
    fig.subplots_adjust(wspace=0.22, hspace=0.50, top=0.87, bottom=0.16, left=0.08, right=0.98)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S20.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s20_s21_marker_recovery_postfix.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s20_marker_recovery_4datasets.pdf")
    args = p.parse_args()
    print("Saved", plot_s20(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
