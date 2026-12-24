#!/usr/bin/env python3
"""Reproduce Supplementary Figures S30 and S31: 5-metric cell-type abundance analysis.

Reads R2 post-fix + R1-corrected per-cell-type tables:
  - ``results/source_data/supp/supp_s30_abundance_5metrics_corr.csv``
  - ``results/source_data/supp/supp_s31_abundance_5metrics_tertiles.csv``
and renders:
  - S30: 5-panel abundance vs. performance Pearson r violins across 7 datasets
  - S31: Rare / Medium / Abundant FM vs. TM comparisons across all 5 metrics
    with two-sided Mann-Whitney U + Benjamini-Hochberg FDR q-values
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

METRICS = ["MAP", "Vote Acc", "Avg Acc", "nDCG", "MRR"]
TM_COLOR = "#D98A4E"
FM_COLOR = "#3B7BBF"


def bh_adjust(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    qvals = np.empty(n, dtype=float)
    running = 1.0
    for rev in range(n - 1, -1, -1):
        i = order[rev]
        running = min(running, pvals[i] * n / (rev + 1))
        qvals[i] = min(running, 1.0)
    return qvals.tolist()


def plot_s30(csv_path: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(5, 1, figsize=(8.4, 10.5), dpi=300, sharex=False)
    for ax, metric in zip(axes, METRICS):
        sub = df[df["metric"] == metric]
        order = sub.groupby("method")["pearson_r"].median().sort_values(ascending=True).index.tolist()
        data = [sub[sub["method"] == m]["pearson_r"].dropna().to_numpy(dtype=float) for m in order]
        pos = np.arange(len(order))
        vp = ax.violinplot(data, positions=pos, widths=0.68, showmeans=False, showmedians=True, showextrema=False)
        for body in vp["bodies"]:
            body.set_facecolor("#89B4D8")
            body.set_edgecolor("#2B5B84")
            body.set_alpha(0.65)
        vp["cmedians"].set_color("#111827")
        for i, vals in enumerate(data):
            jitter = np.linspace(-0.12, 0.12, len(vals))
            ax.scatter(np.full_like(vals, i, dtype=float) + jitter, vals, s=11, color="#1F4E79", alpha=0.85, zorder=4)
        ax.axhline(0.0, color="#6B7280", linestyle="--", linewidth=0.75)
        ax.set_xticks(pos)
        ax.set_xticklabels(order, rotation=24, ha="right", fontsize=6.8)
        ax.set_ylim(-0.75, 1.05)
        ax.set_ylabel(f"{metric}\nPearson r", fontsize=7.5)
        ax.grid(axis="y", linestyle=":", alpha=0.35)

    fig.suptitle("Supplementary Figure 30: Cell-Type Abundance vs. Retrieval Accuracy (5 Metrics, R2 Post-Fix)", fontsize=9.8, fontweight="bold", y=0.99)
    fig.subplots_adjust(hspace=0.58, top=0.95, bottom=0.06, left=0.10, right=0.98)
    return save_figure(fig, out_path)


def plot_s31(csv_path: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, 5, figsize=(13.0, 3.6), dpi=300, sharey=True)
    cats = ["Rare", "Medium", "Abundant"]

    for ax, metric in zip(axes, METRICS):
        pvals, pos_pairs = [], []
        for idx, cat in enumerate(cats):
            sub = df[df["abundance_category"] == cat]
            tm = sub[sub["model_group"] == "TM"][metric].dropna().to_numpy(dtype=float)
            fm = sub[sub["model_group"] == "FM"][metric].dropna().to_numpy(dtype=float)
            p = float(mannwhitneyu(fm, tm, alternative="two-sided").pvalue)
            pvals.append(p)
            p_tm, p_fm = idx - 0.18, idx + 0.18
            pos_pairs.append((p_tm, p_fm))
            bp = ax.boxplot([tm, fm], positions=[p_tm, p_fm], widths=0.28, patch_artist=True, showfliers=False,
                            medianprops={"color": "#111827", "linewidth": 1.1})
            bp["boxes"][0].set_facecolor(TM_COLOR)
            bp["boxes"][1].set_facecolor(FM_COLOR)
            for b in bp["boxes"]:
                b.set_alpha(0.78)
        qvals = bh_adjust(pvals)
        for (p1, p2), q in zip(pos_pairs, qvals):
            star = "***" if q < 1e-3 else "**" if q < 1e-2 else "*" if q < 0.05 else "ns"
            y_bar = 1.03
            ax.plot([p1, p1, p2, p2], [y_bar - 0.02, y_bar, y_bar, y_bar - 0.02], color="#111827", lw=0.7)
            ax.text((p1 + p2) / 2, y_bar + 0.01, f"{star}\nq={q:.1e}" if q < 0.05 else f"ns\nq={q:.2f}",
                    ha="center", va="bottom", fontsize=5.5)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cats, fontsize=7.5)
        ax.set_title(metric, fontsize=8.5, fontweight="bold")
        ax.set_ylim(-0.02, 1.18)
        ax.grid(axis="y", linestyle=":", alpha=0.35)

    axes[0].set_ylabel("Per-cell-type score", fontsize=8.0)
    axes[-1].legend(
        handles=[Patch(facecolor=TM_COLOR, label="Traditional (TM)"), Patch(facecolor=FM_COLOR, label="Foundation (FM)")],
        loc="lower right", frameon=False, fontsize=6.8,
    )
    fig.suptitle("Supplementary Figure 31: FM vs. TM Across Cell-Type Abundance Tertiles (R2 Post-Fix + R1 nDCG)", fontsize=9.8, fontweight="bold", y=0.99)
    fig.subplots_adjust(wspace=0.10, top=0.84, bottom=0.13, left=0.05, right=0.99)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figures S30 and S31.")
    parser.add_argument("--s30-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s30_abundance_5metrics_corr.csv")
    parser.add_argument("--s31-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s31_abundance_5metrics_tertiles.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR / "supp")
    args = parser.parse_args()
    print("Saved", plot_s30(args.s30_csv, args.out_dir / "supp_s30_abundance_5metrics_corr.pdf"))
    print("Saved", plot_s31(args.s31_csv, args.out_dir / "supp_s31_abundance_5metrics_tertiles.pdf"))


if __name__ == "__main__":
    main()
