#!/usr/bin/env python3
"""Reproduce R2 Figure R7: Longitudinal 5xFAD vs. WT Pathology Trajectory Across 80 Mouse Brain Slices."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

# Harmonized FM palette matching Response Figures R7 & R8 (Geneformer=ochre, scGPT=purple)
MODEL_COLORS = {"SCimilarity": "#1F4E79", "CellPLM": "#2D8A68", "Geneformer": "#C4732A", "scGPT": "#7B5AA6"}
MODEL_ORDER = ["SCimilarity", "CellPLM", "Geneformer", "scGPT"]


def plot_figr7(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    ages = ["4mo", "6mo", "8mo", "12mo"]
    models = [m for m in MODEL_ORDER if m in set(df["model"])] + [m for m in sorted(df["model"].unique()) if m not in MODEL_ORDER]
    fig, ax = plt.subplots(figsize=(5.4, 4.0), dpi=300)
    for m in models:
        sub = df[df["model"] == m].groupby("age")["cohens_d"].mean()
        ax.plot(ages, [float(sub.get(a, np.nan)) for a in ages], marker="o", lw=1.7, ms=4.8, color=MODEL_COLORS.get(m, "#4A90C2"), label=m)
    ax.axhline(0.0, color="#6B7280", ls="--", lw=0.85)
    ax.set_xlabel("Mouse 5xFAD Age")
    ax.set_ylabel("Mean 5xFAD vs. WT Cohen's d")
    ax.set_title("Longitudinal 5xFAD vs. WT Trajectory (80 Mouse Slices)", fontsize=9.0, fontweight="normal")
    ax.legend(loc="best", frameon=False, fontsize=7.2)
    ax.grid(True, ls=":", alpha=0.35)
    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot R2 Figure R7 (80 mouse 5xFAD longitudinal slices).")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_r2_ad_5xfad_region_age.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_r2_figr7_mouse_5xfad.pdf")
    args = p.parse_args()
    print("Saved", plot_figr7(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
