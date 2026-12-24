#!/usr/bin/env python3
"""Reproduce Supplementary Figures S18 and S19: PBMC marker recovery across K in {100..300}.

Reads ``results/source_data/supp/supp_s18_s19_pbmc_topk_metrics.csv`` (1,797 marker-eligible
PBMC-Ding queries across 9 query platforms, 12 retrieval methods + Random baseline) and renders:
  - S18 (``supp_s18_pbmc_topk_recall.pdf``):
      a) Top-K Recall curves across K in {100, 150, 200, 250, 300}
      b) Ranked platform-mean Recall violins at K = 150, 200, 250, 300
  - S19 (``supp_s19_pbmc_precision_f1_corr.pdf``):
      5 x 3 grid across K = 100, 150, 200, 250, 300 showing Precision violins, F1 violins,
      and pairwise Recall/Precision/F1 Spearman rank-correlation heatmaps across the 12 methods
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, FM_METHODS, SOURCE_DATA_DIR, apply_nature_style, save_figure

METHOD_COLORS = {
    "UCE": "#1F5A8A",
    "SCimilarity": "#2E7D6F",
    "CellFishing.jl": "#D97724",
    "scMuLan": "#4E79A7",
    "scFoundation": "#7B2CBF",
    "Geneformer": "#B83A2D",
    "CellBlast": "#C4732A",
    "scGPT": "#3A86FF",
    "CellPLM": "#0096C7",
    "LDVAE": "#8D6E63",
    "scVI": "#5C6BC0",
    "PCA": "#78909C",
    "Random": "#9E9E9E",
}


def _draw_ranked_violins(
    ax: plt.Axes,
    sub: pd.DataFrame,
    metric: str,
    ylabel: str,
    ylim: tuple[float, float],
    panel_label: str,
    title: str,
) -> None:
    means = sub.groupby("method")[metric].mean().sort_values(ascending=False)
    order = means.index.tolist()
    data = [sub[sub["method"] == m][metric].to_numpy(dtype=float) for m in order]
    pos = np.arange(len(order), dtype=float)

    parts = ax.violinplot(data, positions=pos, widths=0.72, showmeans=False, showmedians=False, showextrema=False)
    for body, m in zip(parts["bodies"], order):
        if m == "Random":
            fc = "#B0BEC5"
        elif m in FM_METHODS:
            fc = "#5BA3C9"
        else:
            fc = "#E6A87C"
        body.set_facecolor(fc)
        body.set_edgecolor("#1F2933")
        body.set_linewidth(0.55)
        body.set_alpha(0.72)

    rng = np.random.default_rng(7)
    for xi, (vals, m) in enumerate(zip(data, order)):
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(np.full(len(vals), xi) + jitter, vals, s=7.5, color="#1F2933", alpha=0.55, edgecolors="none", zorder=3)
        mu = float(np.mean(vals))
        ax.hlines(mu, xi - 0.24, xi + 0.24, colors="#B83A2D" if m == "Random" else "#111111", linewidth=1.35, zorder=4)

    ax.set_xticks(pos)
    ax.set_xticklabels(order, rotation=42, ha="right", fontsize=6.2)
    ax.set_ylabel(ylabel, fontsize=7.0)
    ax.set_ylim(*ylim)
    ax.set_xlim(-0.65, len(order) - 0.35)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.set_title(title, fontsize=7.8, fontweight="bold", loc="left", pad=4)
    ax.text(-0.14, 1.04, panel_label, transform=ax.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left")


def plot_s18(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.4)
    fig = plt.figure(figsize=(10.2, 9.6), dpi=300)
    outer = GridSpec(2, 1, height_ratios=[1.05, 1.75], hspace=0.34, left=0.075, right=0.83, top=0.925, bottom=0.09)

    # Panel a: Top-K Recall curves across K = 100..300
    ax_a = fig.add_subplot(outer[0, 0])
    ks = sorted(df["k_genes"].unique().tolist())
    order_k100 = df[df["k_genes"] == ks[0]].groupby("method")["recall"].mean().sort_values(ascending=False).index.tolist()
    for m in order_k100:
        sub_m = df[df["method"] == m].groupby("k_genes")["recall"].mean()
        ys = [float(sub_m.loc[k]) for k in ks]
        ls = "--" if m == "Random" else ("-" if m in FM_METHODS else "-.")
        lw = 1.65 if m in ("UCE", "SCimilarity", "CellFishing.jl") else 1.15
        ax_a.plot(
            ks, ys, marker="o", markersize=4.2, linewidth=lw, linestyle=ls,
            color=METHOD_COLORS.get(m, "#64748B"), label=m,
        )
    ax_a.set_xticks(ks)
    ax_a.set_xlabel("Top-K differential genes evaluated (K)", fontsize=7.8)
    ax_a.set_ylabel("Mean Marker Recall (9 PBMC platforms)", fontsize=7.8)
    ax_a.set_title("Top-K ground-truth marker recall across K = 100 to 300", fontsize=8.6, fontweight="bold", loc="left", pad=6)
    ax_a.grid(True, linestyle=":", alpha=0.35)
    ax_a.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=6.9, title="Method (K=100 rank)", title_fontsize=7.0)
    ax_a.text(-0.08, 1.04, "a", transform=ax_a.transAxes, fontsize=10.0, fontweight="bold", va="bottom", ha="left")

    # Panel b: 2 x 2 ranked violins for K = 150, 200, 250, 300
    bot_gs = GridSpecFromSubplotSpec(2, 2, subplot_spec=outer[1, 0], wspace=0.22, hspace=0.52)
    ymax_r = float(df["recall"].max()) * 1.10
    for idx, K in enumerate([150, 200, 250, 300]):
        ax = fig.add_subplot(bot_gs[idx // 2, idx % 2])
        sub = df[df["k_genes"] == K]
        lbl = "b" if idx == 0 else ""
        _draw_ranked_violins(ax, sub, "recall", "Marker Recall", (-0.005, ymax_r), lbl, f"K = {K}")

    fig.suptitle(
        "Supplementary Figure 18: Quantitative Evaluation of PBMC Marker Recovery Across Top-K Genes",
        fontsize=10.2, fontweight="bold", y=0.975,
    )
    return save_figure(fig, out_path)


def plot_s19(df: pd.DataFrame, out_path: Path) -> Path:
    apply_nature_style(base_font=7.0)
    ks = [100, 150, 200, 250, 300]
    fig = plt.figure(figsize=(11.2, 13.4), dpi=300)
    gs = GridSpec(
        5, 3, width_ratios=[1.45, 1.45, 0.78],
        wspace=0.30, hspace=0.58, left=0.065, right=0.915, top=0.942, bottom=0.06,
    )

    ymax_p = max(0.22, float(df["precision"].max()) * 1.08)
    ymax_f = max(0.16, float(df["f1"].max()) * 1.08)
    letters = [
        ("a", "b", "c"),
        ("d", "e", "f"),
        ("g", "h", "i"),
        ("j", "k", "l"),
        ("m", "n", "o"),
    ]
    metric_cols = ["recall", "precision", "f1"]
    metric_lbls = ["Recall", "Precision", "F1"]
    im = None

    for r, K in enumerate(ks):
        sub = df[df["k_genes"] == K]
        ax_p = fig.add_subplot(gs[r, 0])
        ax_f = fig.add_subplot(gs[r, 1])
        ax_h = fig.add_subplot(gs[r, 2])

        _draw_ranked_violins(ax_p, sub, "precision", "Precision", (-0.004, ymax_p), letters[r][0], f"K = {K}")
        _draw_ranked_violins(ax_f, sub, "f1", "F1 score", (-0.004, ymax_f), letters[r][1], f"K = {K}")

        # 3 x 3 pairwise Spearman rank correlation across the 12 retrieval methods (excl. Random)
        sub12 = sub[sub["method"] != "Random"].groupby("method")[metric_cols].mean()
        corr = np.ones((3, 3), dtype=float)
        for i in range(3):
            for j in range(3):
                if i != j:
                    corr[i, j] = float(spearmanr(sub12[metric_cols[i]], sub12[metric_cols[j]]).statistic)

        im = ax_h.imshow(corr, vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="equal")
        for i in range(3):
            for j in range(3):
                val = corr[i, j]
                txt_col = "#FFFFFF" if val >= 0.65 else "#111111"
                ax_h.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=6.6, fontweight="bold", color=txt_col)
        ax_h.set_xticks(range(3))
        ax_h.set_xticklabels(metric_lbls, rotation=28, ha="right", fontsize=6.6)
        ax_h.set_yticks(range(3))
        ax_h.set_yticklabels(metric_lbls, fontsize=6.6)
        ax_h.set_title(f"K = {K}", fontsize=7.8, fontweight="bold", loc="left", pad=4)
        ax_h.text(-0.28, 1.04, letters[r][2], transform=ax_h.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left")
        for sp_name in ("top", "right", "bottom", "left"):
            ax_h.spines[sp_name].set_visible(True)
            ax_h.spines[sp_name].set_linewidth(0.55)

    # Dedicated non-colliding colorbar axis on the right margin
    if im is not None:
        cax = fig.add_axes([0.935, 0.34, 0.015, 0.32])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("Spearman ρ (12 methods)", fontsize=7.4)
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.ax.tick_params(labelsize=6.8)

    fig.suptitle(
        "Supplementary Figure 19: Complementary Marker-Recovery Metrics (Precision, F1) and Ranking Agreement in PBMC",
        fontsize=10.0, fontweight="bold", y=0.978,
    )
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figures S18 and S19.")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s18_s19_pbmc_topk_metrics.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR / "supp")
    args = parser.parse_args()
    df = pd.read_csv(args.input)
    print("Saved", plot_s18(df, args.out_dir / "supp_s18_pbmc_topk_recall.pdf"))
    print("Saved", plot_s19(df, args.out_dir / "supp_s19_pbmc_precision_f1_corr.pdf"))


if __name__ == "__main__":
    main()
