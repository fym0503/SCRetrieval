#!/usr/bin/env python3
"""Reproduce Supplementary Figure S31: FM vs. TM Across Cell-Type Abundance Tertiles (5 Metrics)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

METRICS = ["MAP", "Vote Acc", "Avg Acc", "nDCG", "MRR"]
TM_COLOR, FM_COLOR = "#D98A4E", "#3B7BBF"


def bh_adjust(pvals: list[float]) -> list[float]:
    n, order = len(pvals), np.argsort(pvals)
    qvals, running = np.empty(n, dtype=float), 1.0
    for rev in range(n - 1, -1, -1):
        i = order[rev]
        running = min(running, pvals[i] * n / (rev + 1))
        qvals[i] = min(running, 1.0)
    return qvals.tolist()


def plot_s31(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    fig, axes = plt.subplots(1, 5, figsize=(13.0, 3.6), dpi=300, sharey=True)
    cats = ["Rare", "Medium", "Abundant"]
    for ax, metric in zip(axes, METRICS):
        pvals, pairs = [], []
        for idx, cat in enumerate(cats):
            sub = df[df["abundance_category"] == cat]
            tm = sub[sub["model_group"] == "TM"][metric].dropna().to_numpy(float)
            fm = sub[sub["model_group"] == "FM"][metric].dropna().to_numpy(float)
            pvals.append(float(mannwhitneyu(fm, tm, alternative="two-sided").pvalue))
            pairs.append((idx - 0.18, idx + 0.18))
            bp = ax.boxplot([tm, fm], positions=[idx - 0.18, idx + 0.18], widths=0.28, patch_artist=True, showfliers=False, medianprops={"color": "#111827", "lw": 1.1})
            bp["boxes"][0].set_facecolor(TM_COLOR); bp["boxes"][1].set_facecolor(FM_COLOR)
            for b in bp["boxes"]: b.set_alpha(0.78)
        for (p1, p2), q in zip(pairs, bh_adjust(pvals)):
            star = "***" if q < 1e-3 else "**" if q < 1e-2 else "*" if q < 0.05 else "ns"
            ax.plot([p1, p1, p2, p2], [1.01, 1.03, 1.03, 1.01], color="#111827", lw=0.7)
            ax.text((p1 + p2) / 2, 1.04, f"{star}\nq={q:.1e}" if q < 0.05 else f"ns\nq={q:.2f}", ha="center", va="bottom", fontsize=5.5)
        ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, fontsize=7.5)
        ax.set_title(metric, fontsize=8.5, fontweight="bold"); ax.set_ylim(-0.02, 1.18); ax.grid(axis="y", ls=":", alpha=0.35)
    axes[0].set_ylabel("Per-cell-type score", fontsize=8.0)
    axes[-1].legend(handles=[Patch(fc=TM_COLOR, label="Traditional (TM)"), Patch(fc=FM_COLOR, label="Foundation (FM)")], loc="lower right", frameon=False, fontsize=6.8)
    fig.suptitle("Supplementary Figure 31: FM vs. TM Across Cell-Type Abundance Tertiles (R2 Post-Fix + R1 nDCG)", fontsize=9.8, fontweight="bold", y=0.99)
    fig.subplots_adjust(wspace=0.10, top=0.84, bottom=0.13, left=0.05, right=0.99)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S31.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s31_abundance_5metrics_tertiles.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s31_abundance_5metrics_tertiles.pdf")
    args = p.parse_args()
    print("Saved", plot_s31(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
