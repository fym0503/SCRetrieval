#!/usr/bin/env python3
"""Reproduce Main Figure 5b: Rare (<100) vs. Abundant (>2,000) architecture comparison.

Reads ``results/source_data/fig5/fig5b_abundance_tertiles_map.csv`` (or ``--metric nDCG``
for ``fig5b_abundance_tertiles_ndcg.csv``), contrasts Parametric TMs (scVI, LDVAE, PCA,
CellBlast), Pretrained FMs (7 models), and non-parametric LSH (CellFishing.jl) on Rare
(<100 cells) vs. Abundant (>2,000 cells) cell types using two-sided paired Wilcoxon
signed-rank tests across matched cell types, in 1:1 GraphPad Prism style.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, save_figure

PRISM_PARAM_TM = "#C2D4F0"
PRISM_FM = "#5A9BC8"
PRISM_LSH = "#2B7BB9"
PARAM_TM_SET = {"scVI", "PCA", "LDVAE", "CellBlast", "scvi", "pca", "linearscvi", "cellblast"}


def _arch_label(method_name: str) -> str:
    m = str(method_name)
    if m.lower() in {"cellfishing", "cellfishing.jl"}:
        return "LSH"
    if m in PARAM_TM_SET or m.lower() in PARAM_TM_SET:
        return "Parametric TM"
    return "Pretrained FM"


def _fmt_p(p: float) -> str:
    if p >= 0.05:
        return "n.s."
    if p < 0.001:
        return "$\\mathit{P}$ < 0.001"
    if p < 0.01:
        return f"$\\mathit{{P}}$ = {p:.4f}"
    return f"$\\mathit{{P}}$ = {p:.3f}"


def plot_fig5b(input_csv: Path, out_path: Path, metric_col: str = "MAP") -> Path:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.default": "regular",
            "text.color": "#000000",
            "axes.edgecolor": "#000000",
            "axes.labelcolor": "#000000",
            "xtick.color": "#000000",
            "ytick.color": "#000000",
            "axes.linewidth": 1.25,
            "xtick.major.width": 1.25,
            "ytick.major.width": 1.25,
            "xtick.major.size": 5.0,
            "ytick.major.size": 5.0,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    df = pd.read_csv(input_csv)
    model_col = "model_display" if "model_display" in df.columns else "model"
    df["arch"] = df[model_col].map(_arch_label)

    if "cell_count" in df.columns:
        rare_df = df[df["cell_count"] < 100]
        abund_df = df[df["cell_count"] > 2000]
        xlabels = ["Rare\n(<100)", "Abundant\n(>2,000)"]
    else:
        rare_df = df[df["abundance"] == "Rare"]
        abund_df = df[df["abundance"] == "Abundant"]
        xlabels = ["Rare", "Abundant"]

    rare_ct = rare_df.groupby(["dataset", "cell_type", "arch"])[metric_col].mean().unstack().dropna()
    abund_ct = abund_df.groupby(["dataset", "cell_type", "arch"])[metric_col].mean().unstack().dropna()

    p_rare_fm_tm = float(wilcoxon(rare_ct["Pretrained FM"], rare_ct["Parametric TM"]).pvalue)
    p_rare_lsh_tm = float(wilcoxon(rare_ct["LSH"], rare_ct["Parametric TM"]).pvalue)
    p_abund_fm_tm = float(wilcoxon(abund_ct["Pretrained FM"], abund_ct["Parametric TM"]).pvalue)
    p_abund_lsh_tm = float(wilcoxon(abund_ct["LSH"], abund_ct["Parametric TM"]).pvalue)

    fig, ax = plt.subplots(figsize=(3.55, 4.15), dpi=300)
    arch_order = [
        ("Parametric TM", PRISM_PARAM_TM, -0.32),
        ("Pretrained FM", PRISM_FM, 0.0),
        ("LSH", PRISM_LSH, +0.32),
    ]
    groups = [(0.0, rare_ct), (1.36, abund_ct)]
    rng = np.random.default_rng(42)

    for gx, ct_df in groups:
        for arch_name, col, dx in arch_order:
            vals = ct_df[arch_name].dropna().to_numpy(dtype=float)
            pos = gx + dx
            ax.boxplot(
                [vals],
                positions=[pos],
                widths=0.22,
                patch_artist=True,
                showfliers=False,
                whis=(5, 95),
                zorder=2,
                boxprops={"facecolor": col, "edgecolor": "#000000", "linewidth": 1.05},
                medianprops={"color": "#000000", "linewidth": 1.75},
                whiskerprops={"color": "#000000", "linewidth": 1.0},
                capprops={"color": "#000000", "linewidth": 1.0},
            )
            jitter = rng.uniform(-0.048, 0.048, size=len(vals))
            ax.scatter(np.full(len(vals), pos) + jitter, vals, s=7.5, color="#000000", linewidths=0, zorder=4)

    def draw_bracket(x0: float, x1: float, y0: float, y1: float, y_top: float, label: str) -> None:
        ax.plot([x0, x0, x1, x1], [y0, y_top, y_top, y1], color="#000000", lw=1.05, clip_on=False)
        ax.text((x0 + x1) / 2.0, y_top + 0.04, label, ha="center", va="bottom", fontsize=11.4, color="#000000", clip_on=False)

    draw_bracket(-0.32, 0.00, 0.88, 0.94, 1.07, _fmt_p(p_rare_fm_tm))
    draw_bracket(-0.32, +0.32, 1.18, 1.06, 1.32, _fmt_p(p_rare_lsh_tm))
    draw_bracket(1.36 - 0.32, 1.36 + 0.00, 1.02, 1.02, 1.08, _fmt_p(p_abund_fm_tm))
    draw_bracket(1.36 - 0.32, 1.36 + 0.32, 1.24, 1.06, 1.32, _fmt_p(p_abund_lsh_tm))

    ax.set_xticks([0.0, 1.36])
    ax.set_xticklabels(xlabels, fontsize=11.0)
    ax.set_ylabel(metric_col, fontsize=12.0, labelpad=4)
    ax.set_xlim(-0.58, 1.94)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(axis="y", labelsize=11.5)
    ax.spines["left"].set_bounds(0.0, 1.0)
    ax.spines["bottom"].set_bounds(-0.58, 1.94)

    handles = [
        Patch(facecolor=PRISM_PARAM_TM, edgecolor="#000000", lw=1.0, label="Param. TM"),
        Patch(facecolor=PRISM_FM, edgecolor="#000000", lw=1.0, label="FM"),
        Patch(facecolor=PRISM_LSH, edgecolor="#000000", lw=1.0, label="CellFishing.jl"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.48, -0.22),
        ncol=3,
        frameon=False,
        fontsize=10.2,
        handlelength=1.25,
        handleheight=0.85,
        handletextpad=0.38,
        columnspacing=0.80,
    )

    fig.subplots_adjust(left=0.22, right=0.98, top=0.72, bottom=0.24)
    return save_figure(fig, out_path, pad_inches=0.06)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 5b (Rare <100 vs Abundant >2,000 architecture comparison).")
    parser.add_argument("--metric", choices=["MAP", "nDCG"], default="MAP")
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig5" / "fig5b_abundance_tertiles.pdf",
    )
    args = parser.parse_args()
    default_csv = (
        SOURCE_DATA_DIR / "fig5" / "fig5b_abundance_tertiles_map.csv"
        if args.metric == "MAP"
        else SOURCE_DATA_DIR / "fig5" / "fig5b_abundance_tertiles_ndcg.csv"
    )
    saved = plot_fig5b(args.input or default_csv, args.out, metric_col=args.metric)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
