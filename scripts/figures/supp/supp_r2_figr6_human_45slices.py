#!/usr/bin/env python3
"""Reproduce R2 Figure R6: Human Cortical GM vs. WM Similarity Separation Across 45 Independent AD Slices."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

# Harmonized FM palette matching Response Figures R7 & R8 (Geneformer=ochre, scGPT=purple)
MODEL_COLORS = {"SCimilarity": "#1F4E79", "CellPLM": "#2D8A68", "Geneformer": "#C4732A", "scGPT": "#7B5AA6"}
MODEL_ORDER = ["SCimilarity", "CellPLM", "Geneformer", "scGPT"]


def plot_figr6(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    df = df.assign(delta=df["gm"] - df["wm"])
    models = [m for m in MODEL_ORDER if m in set(df["model"])] + [m for m in sorted(df["model"].unique()) if m not in MODEL_ORDER]
    fig, ax = plt.subplots(figsize=(5.4, 4.0), dpi=300)
    bp = ax.boxplot([df[df["model"] == m]["delta"].dropna().to_numpy(float) for m in models], patch_artist=True, widths=0.52, medianprops={"color": "#111827", "lw": 1.2})
    for patch, m in zip(bp["boxes"], models):
        patch.set_facecolor(MODEL_COLORS.get(m, "#4A90C2")); patch.set_alpha(0.82)
    ax.axhline(0.0, color="#C0392B", ls="--", lw=0.85)
    ax.set_xticks(range(1, len(models) + 1)); ax.set_xticklabels(models, rotation=18, ha="right", fontsize=7.8)
    ax.set_ylabel("GM − WM Similarity (45 human slices)")
    ax.set_title("Cortical Gray vs. White Matter Separation (GSE220442 & GSE233208)", fontsize=8.8, fontweight="normal")
    ax.grid(axis="y", ls=":", alpha=0.35)
    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot R2 Figure R6 (45 human AD slices GM vs. WM).")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_r2_ad_gm_wm_45slices.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_r2_figr6_human_45slices.pdf")
    args = p.parse_args()
    print("Saved", plot_figr6(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
