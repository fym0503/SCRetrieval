#!/usr/bin/env python3
"""Reproduce Supplementary Figure S16b-d: SCimilarity rare-cell similarity curves & adaptive boundaries."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure


def plot_s16bcd(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    fig = plt.figure(figsize=(6.8, 7.8), dpi=300)
    outer = GridSpec(3, 1, hspace=0.45, left=0.11, right=0.97, top=0.91, bottom=0.11)

    for idx_p, pid in enumerate(["b", "c", "d"]):
        sub = df[df["panel"] == pid].sort_values("rank")
        if sub.empty:
            continue
        pair = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[idx_p], hspace=0.16)
        r0 = sub.iloc[0]
        ct, rcnt, rtot, keep, knee = str(r0["celltype"]), int(r0["ref_count"]), int(r0["ref_total"]), int(r0["adaptive_keep"]), int(r0["knee_rank"])
        lmean, rmean = float(r0["left_mean"]), float(r0["right_mean"])
        ranks, sims = sub["rank"].to_numpy(float), sub["similarity"].to_numpy(float)
        same, ret = sub["same_type"].to_numpy(int) == 1, sub["retained_adaptive"].to_numpy(int) == 1
        ymin, ymax = float(np.min(sims)), float(np.max(sims))
        pad = max((ymax - ymin) * 0.16, 0.004)

        for row_sub, mode in enumerate(["fixed", "adaptive"]):
            ax = fig.add_subplot(pair[row_sub, 0])
            ax.plot(ranks, sims, color="#94A3B8", lw=0.75, zorder=1)
            if mode == "fixed":
                ax.scatter(ranks[same], sims[same], s=20, color="#2B6CB0", ec="#1F2933", lw=0.3, zorder=3)
                ax.scatter(ranks[~same], sims[~same], s=18, color="#E07A2F", ec="#1F2933", lw=0.3, zorder=2)
                ax.text(0.98, 0.90, f"Fixed Top50 | Recall {float(r0['fixed_recall']):.3f} | Same {int(r0['fixed_same'])}/50", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#CBD5E1", lw=0.5, alpha=0.92))
                ax.set_xticklabels([])
                ax.set_title(f"{ct} (rare) · Ref {rcnt}/{rtot} ({100.0 * rcnt / max(rtot, 1):.2f}%)", fontsize=8.0, fontweight="bold", loc="left", pad=4)
                ax.text(-0.11, 1.08, pid, transform=ax.transAxes, fontsize=9.6, fontweight="bold", va="bottom", ha="left")
            else:
                ax.scatter(ranks[ret & same], sims[ret & same], s=20, color="#2B6CB0", ec="#1F2933", lw=0.3, zorder=4)
                ax.scatter(ranks[ret & (~same)], sims[ret & (~same)], s=18, color="#E07A2F", ec="#1F2933", lw=0.3, zorder=3)
                ax.scatter(ranks[(~ret) & same], sims[(~ret) & same], s=16, fc="none", ec="#2B6CB0", lw=0.7, zorder=2)
                ax.scatter(ranks[(~ret) & (~same)], sims[(~ret) & (~same)], s=15, fc="none", ec="#E07A2F", lw=0.7, zorder=2)
                ax.axvline(keep + 0.5, color="#7B2CBF", ls="--", lw=1.2, zorder=5)
                if np.isfinite(lmean) and np.isfinite(rmean) and 10 <= knee <= 40:
                    ax.hlines(lmean, knee - 9.5, knee + 0.5, colors="#7B2CBF", lw=1.6, zorder=5)
                    ax.hlines(rmean, knee + 0.5, knee + 10.5, colors="#7B2CBF", lw=1.6, zorder=5)
                ax.text(0.98, 0.90, f"Adaptive (retain {keep}) | Recall {float(r0['adaptive_recall']):.3f} | Same {int(r0['adaptive_same'])}/{keep}", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, bbox=dict(boxstyle="round,pad=0.22", fc="#F5F3FF", ec="#7B2CBF", lw=0.5, alpha=0.92))
                if idx_p == 2:
                    ax.set_xlabel("Retrieved rank", fontsize=7.6)
            ax.set_xlim(0, 51); ax.set_xticks([1, 25, 50]); ax.set_ylim(ymin - pad, ymax + pad * 1.45)
            ax.set_ylabel("Cosine sim.", fontsize=7.0); ax.grid(axis="y", ls=":", alpha=0.3)

    handles = [
        Line2D([0], [0], marker="o", color="w", mfc="#2B6CB0", mec="#1F2933", ms=5.5, label="Same type"),
        Line2D([0], [0], marker="o", color="w", mfc="#E07A2F", mec="#1F2933", ms=5.5, label="Other types"),
        Line2D([0], [0], marker="o", color="w", mfc="none", mec="#64748B", ms=5.5, label="Discarded"),
        Line2D([0], [0], color="#7B2CBF", lw=1.6, label="Window means"),
        Line2D([0], [0], color="#7B2CBF", lw=1.2, ls="--", label="Boundary (w=10)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.015), ncol=5, frameon=False, fontsize=6.8)
    fig.suptitle("Supplementary Figure 16b–d: SCimilarity Rare-Cell Adaptive Neighborhood Examples", fontsize=9.8, fontweight="bold", y=0.975)
    return save_figure(fig, out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot Supplementary Figure S16b-d.")
    p.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s16bcd_examples.csv")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s16bcd_adaptive_examples.pdf")
    args = p.parse_args()
    print("Saved", plot_s16bcd(pd.read_csv(args.input), args.out))


if __name__ == "__main__":
    main()
