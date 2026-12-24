#!/usr/bin/env python3
"""Reproduce Supplementary Figure S32: Sequencing-Protocol FM vs. TM Effect Sizes (PBMC-Ding)."""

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
COLORS = ["#2B5B84", "#4A90C2", "#2D8A68", "#D98A4E", "#8B5A9B"]


def plot_s32(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.8)
    df = df.sort_values("Mean_Effect_Size", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)
    y, h = np.arange(len(df)), 0.14
    for idx, (m, c) in enumerate(zip(METRICS, COLORS)):
        ax.barh(y + (idx - 2) * h, df[m].to_numpy(float), height=h, color=c, label=m, alpha=0.88)
    ax.set_yticks(y); ax.set_yticklabels(df["Protocol"], fontsize=7.5)
    ax.set_xlabel("FM − TM Cohen's d Effect Size (R1-Corrected nDCG)")
    ax.set_title("Supplementary Figure 32: Sequencing-Protocol FM vs. TM Effect Sizes (PBMC-Ding)", fontsize=9.0, fontweight="bold")
    ax.grid(axis="x", ls=":", alpha=0.4); ax.legend(loc="lower right", frameon=False, fontsize=7.2)
    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S32.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s32_protocol_effect_sizes.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s32_protocol_effect_sizes.pdf")
    args = p.parse_args()
    print("Saved", plot_s32(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
