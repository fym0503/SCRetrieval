#!/usr/bin/env python3
"""Reproduce Supplementary Figure S16: Adaptive neighborhoods for rare-cell marker recovery in Pancreas.

Reads:
  - ``results/source_data/supp/supp_s16a_ref_composition.csv``
  - ``results/source_data/supp/supp_s16bcd_examples.csv``
  - ``results/source_data/supp/supp_s16efg_rare_summary.csv``

Renders:
  - Panel a: Pancreas reference cell counts (log scale) across the 4 excluded query platforms
    with [R] (<1%), [M] (1-5%), [C] (>=5%), [R/M], and [M/C] labels
  - Panels b-d: Three SCimilarity rare-cell queries comparing Fixed Top-50 (top) vs. Adaptive
    local-window (w=10, bottom) selection, showing similarity curves, window means, boundary,
    and Top-100 recall / same-type counts
  - Panels e-g: Recall, Precision, and F1 on rare Pancreas queries across all 12 models
    (including CellFishing.jl), comparing Fixed Top-50 vs. Adaptive selection
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

PLAT_COLORS = {
    "celseq": "#2B5B84",
    "celseq2": "#5BA3C9",
    "fluidigmc1": "#D98A4E",
    "smartseq2": "#2E7D6F",
}
MODEL_ORDER_12 = [
    "CellPLM", "scMuLan", "Geneformer", "scGPT", "SCimilarity", "UCE",
    "scFoundation", "scVI", "LDVAE", "PCA", "CellBlast", "CellFishing.jl",
]


def plot_s16(df_comp: pd.DataFrame, df_ex: pd.DataFrame, df_rare: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.2)
    fig = plt.figure(figsize=(13.2, 8.6), dpi=300)
    outer = GridSpec(1, 3, width_ratios=[1.25, 1.55, 1.15], wspace=0.28, left=0.11, right=0.985, top=0.91, bottom=0.09)

    # ------------------------------------------------------------------
    # Panel a: Pancreas reference composition (log-scale horizontal bars)
    # ------------------------------------------------------------------
    ax_a = fig.add_subplot(outer[0, 0])
    ct_order = (
        df_comp.groupby("celltype")["ref_count"].mean().sort_values(ascending=True).index.tolist()
    )
    tag_map = df_comp.drop_duplicates("celltype").set_index("celltype")["label_tag"].to_dict()
    plats = ["celseq", "celseq2", "fluidigmc1", "smartseq2"]
    y_base = np.arange(len(ct_order), dtype=float)
    bar_h = 0.19

    for pi, pl in enumerate(plats):
        sub = df_comp[df_comp["excluded_platform"] == pl].set_index("celltype")
        vals = [max(float(sub.loc[ct, "ref_count"]), 0.8) if ct in sub.index else 0.8 for ct in ct_order]
        offset = (pi - 1.5) * bar_h
        ax_a.barh(
            y_base + offset, vals, height=bar_h * 0.92,
            color=PLAT_COLORS[pl], edgecolor="#1F2933", linewidth=0.25, alpha=0.88, label=pl,
        )

    ax_a.set_xscale("log")
    ax_a.set_xlim(1, 3500)
    ax_a.set_yticks(y_base)
    ax_a.set_yticklabels([f"{ct.replace('_', ' ')} {tag_map[ct]}" for ct in ct_order], fontsize=6.7)
    ax_a.set_xlabel("Reference cells (log scale)", fontsize=7.6)
    ax_a.set_title("Pancreas reference composition", fontsize=8.4, fontweight="bold", loc="left", pad=8)
    ax_a.grid(axis="x", linestyle=":", alpha=0.35)
    ax_a.legend(title="Excluded query platform", title_fontsize=6.5, fontsize=6.3, loc="lower right", frameon=True, framealpha=0.9)
    ax_a.text(-0.34, 1.02, "a", transform=ax_a.transAxes, fontsize=9.8, fontweight="bold", va="bottom", ha="left")

    # ------------------------------------------------------------------
    # Panels b-d: Three SCimilarity rare queries (Fixed Top-50 vs Adaptive)
    # ------------------------------------------------------------------
    mid_gs = GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[0, 1], hspace=0.42)
    for idx_p, pid in enumerate(["b", "c", "d"]):
        sub = df_ex[df_ex["panel"] == pid].sort_values("rank")
        if sub.empty:
            continue
        pair_gs = GridSpecFromSubplotSpec(2, 1, subplot_spec=mid_gs[idx_p], hspace=0.14)
        ct = str(sub["celltype"].iloc[0])
        rcnt = int(sub["ref_count"].iloc[0])
        rtot = int(sub["ref_total"].iloc[0])
        keep = int(sub["adaptive_keep"].iloc[0])
        knee = int(sub["knee_rank"].iloc[0])
        lmean = float(sub["left_mean"].iloc[0])
        rmean = float(sub["right_mean"].iloc[0])
        fix_same = int(sub["fixed_same"].iloc[0])
        adp_same = int(sub["adaptive_same"].iloc[0])
        fix_rec = float(sub["fixed_recall"].iloc[0])
        adp_rec = float(sub["adaptive_recall"].iloc[0])

        ranks = sub["rank"].to_numpy(dtype=float)
        sims = sub["similarity"].to_numpy(dtype=float)
        same = sub["same_type"].to_numpy(dtype=int) == 1
        retained = sub["retained_adaptive"].to_numpy(dtype=int) == 1
        ymin, ymax = float(np.min(sims)), float(np.max(sims))
        pad = max((ymax - ymin) * 0.16, 0.004)

        for row_sub, mode in enumerate(["fixed", "adaptive"]):
            ax = fig.add_subplot(pair_gs[row_sub, 0])
            ax.plot(ranks, sims, color="#94A3B8", linewidth=0.7, zorder=1)
            if mode == "fixed":
                ax.scatter(ranks[same], sims[same], s=18, color="#2B6CB0", edgecolors="#1F2933", linewidths=0.3, zorder=3)
                ax.scatter(ranks[~same], sims[~same], s=16, color="#E07A2F", edgecolors="#1F2933", linewidths=0.3, zorder=2)
                ax.text(
                    0.98, 0.90,
                    f"Fixed Top50 | Recall {fix_rec:.3f} | Same {fix_same}/50",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6.1,
                    bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", ec="#CBD5E1", lw=0.5, alpha=0.9),
                )
                ax.set_xticklabels([])
                pct = 100.0 * rcnt / max(rtot, 1)
                ax.set_title(
                    f"{ct} (rare) · Ref {rcnt}/{rtot} ({pct:.2f}%)",
                    fontsize=7.6, fontweight="bold", loc="left", pad=4,
                )
                ax.text(-0.14, 1.08, pid, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")
            else:
                # Retained solid points; discarded open points
                ax.scatter(ranks[retained & same], sims[retained & same], s=18, color="#2B6CB0", edgecolors="#1F2933", linewidths=0.3, zorder=4)
                ax.scatter(ranks[retained & (~same)], sims[retained & (~same)], s=16, color="#E07A2F", edgecolors="#1F2933", linewidths=0.3, zorder=3)
                ax.scatter(ranks[(~retained) & same], sims[(~retained) & same], s=15, facecolors="none", edgecolors="#2B6CB0", linewidths=0.65, zorder=2)
                ax.scatter(ranks[(~retained) & (~same)], sims[(~retained) & (~same)], s=14, facecolors="none", edgecolors="#E07A2F", linewidths=0.65, zorder=2)
                ax.axvline(keep + 0.5, color="#7B2CBF", linestyle="--", linewidth=1.1, zorder=5)
                if np.isfinite(lmean) and np.isfinite(rmean) and 10 <= knee <= 40:
                    ax.hlines(lmean, knee - 9.5, knee + 0.5, colors="#7B2CBF", linewidth=1.5, zorder=5)
                    ax.hlines(rmean, knee + 0.5, knee + 10.5, colors="#7B2CBF", linewidth=1.5, zorder=5)
                ax.text(
                    0.98, 0.90,
                    f"Adaptive (retain {keep}) | Recall {adp_rec:.3f} | Same {adp_same}/{keep}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=6.1,
                    bbox=dict(boxstyle="round,pad=0.2", fc="#F5F3FF", ec="#7B2CBF", lw=0.5, alpha=0.92),
                )
                if idx_p == 2:
                    ax.set_xlabel("Retrieved rank", fontsize=7.2)
            ax.set_xlim(0, 51)
            ax.set_xticks([1, 25, 50])
            ax.set_ylim(ymin - pad, ymax + pad * 1.45)
            ax.set_ylabel("Sim.", fontsize=6.6)
            ax.grid(axis="y", linestyle=":", alpha=0.3)

    # ------------------------------------------------------------------
    # Panels e-g: 12-model Rare-Type Recall / Precision / F1 bars
    # ------------------------------------------------------------------
    right_gs = GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[0, 2], hspace=0.36)
    models_present = [m for m in MODEL_ORDER_12 if m in df_rare["method"].unique()]
    y_m = np.arange(len(models_present), dtype=float)
    bh = 0.36
    for idx_m, (mcol, mlabel, pid) in enumerate([
        ("recall", "Marker recall", "e"),
        ("precision", "Marker precision", "f"),
        ("f1", "Marker F1", "g"),
    ]):
        ax = fig.add_subplot(right_gs[idx_m, 0])
        fix_df = df_rare[df_rare["mode"] == "Fixed Top50"].set_index("method")
        adp_df = df_rare[df_rare["mode"] == "Adaptive"].set_index("method")
        v_fix = [float(fix_df.loc[m, mcol]) for m in models_present]
        v_adp = [float(adp_df.loc[m, mcol]) for m in models_present]

        ax.barh(y_m + bh / 2, v_fix, height=bh, color="#94A3B8", edgecolor="#1F2933", linewidth=0.3, label="Fixed Top50")
        ax.barh(y_m - bh / 2, v_adp, height=bh, color="#2B5B84", edgecolor="#1F2933", linewidth=0.3, label="Adaptive")
        ax.set_yticks(y_m)
        ax.set_yticklabels(models_present, fontsize=6.1)
        ax.invert_yaxis()
        ax.set_xlabel(mlabel, fontsize=7.0)
        ax.set_title("Rare types (12 models)", fontsize=7.6, fontweight="bold", loc="left", pad=4)
        ax.grid(axis="x", linestyle=":", alpha=0.35)
        ax.text(-0.28, 1.04, pid, transform=ax.transAxes, fontsize=9.5, fontweight="bold", va="bottom", ha="left")

    # Unified footer legend
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#2B6CB0", markeredgecolor="#1F2933", markersize=5.5, label="Same cell type"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#E07A2F", markeredgecolor="#1F2933", markersize=5.5, label="Other cell types"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor="#64748B", markersize=5.5, label="Discarded"),
        Line2D([0], [0], color="#7B2CBF", lw=1.6, label="Window means"),
        Line2D([0], [0], color="#7B2CBF", lw=1.2, ls="--", label="Adaptive boundary"),
        Patch(facecolor="#94A3B8", edgecolor="#1F2933", lw=0.4, label="Fixed Top50"),
        Patch(facecolor="#2B5B84", edgecolor="#1F2933", lw=0.4, label="Adaptive (w=10)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.54, 0.008), ncol=7, frameon=False, fontsize=6.9, columnspacing=1.1)
    fig.suptitle(
        "Supplementary Figure 16: Adaptive Neighborhoods for Rare-Cell Marker Recovery in Pancreas",
        fontsize=10.6, fontweight="bold", y=0.975,
    )
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figure S16.")
    parser.add_argument("--comp-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s16a_ref_composition.csv")
    parser.add_argument("--ex-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s16bcd_examples.csv")
    parser.add_argument("--rare-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s16efg_rare_summary.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_s16_adaptive_rare.pdf")
    args = parser.parse_args()
    print("Saved", plot_s16(pd.read_csv(args.comp_csv), pd.read_csv(args.ex_csv), pd.read_csv(args.rare_csv), args.out))


if __name__ == "__main__":
    main()
