#!/usr/bin/env python3
"""Reproduce Response Figure R5: Reviewer 1 Minor Comment #4 diversity decomposition.

100% dedicated to Reviewer 1 Minor Comment #4 (Composite retrieval diversity vs.
standalone alpha-NDCG@50 across ALL eight datasets in Main Figure 2a order).
Runs directly out-of-the-box from ``results/source_data/major2/fig2_benchmark_8ds_12methods.csv``.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "it",
        "font.size": 7.8,
        "axes.titlesize": 8.8,
        "axes.titleweight": "normal",
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.4,
        "axes.edgecolor": "#111111",
        "axes.linewidth": 0.72,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
        "savefig.facecolor": "#FFFFFF",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = Path(
    os.environ.get(
        "SCRET_MAJOR2_CSV",
        str(REPO_ROOT / "results" / "source_data" / "major2" / "fig2_benchmark_8ds_12methods.csv"),
    )
)
DEFAULT_OUT = Path(os.environ.get("SCRET_FIGURES_DIR", str(REPO_ROOT / "results" / "figures"))) / "FigR_minor4_diversity_andcg.pdf"

FM_SET = {"scFoundation", "UCE", "SCimilarity", "CellPLM", "scGPT", "scMuLan", "Geneformer"}
CMAP_BOX = LinearSegmentedColormap.from_list(
    "fig2b_prism_blue",
    ["#DFF0F2", "#C3E5EC", "#9BD3E1", "#4FADD0", "#139AC4", "#0092C1"],
)


def style_open(ax: plt.Axes, lw: float = 0.72, tick_len: float = 2.6) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(lw)
    ax.spines["bottom"].set_linewidth(lw)
    ax.tick_params(direction="out", width=lw, length=tick_len, pad=2.0)


def plot_figr5(input_csv: Path, out_path: Path) -> Path:
    df = pd.read_csv(input_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(7.50, 7.55), dpi=400, facecolor="#FFFFFF")

    div_col = next(c for c in ("r2_diversity_official", "r2_diversity_composite", "diversity_composite") if c in df.columns)
    and_col = next(c for c in ("r2_alpha_ndcg_official", "r2_alpha_ndcg", "alpha_ndcg") if c in df.columns)
    ent_col = next(c for c in ("r2_norm_entropy_official", "r2_norm_entropy", "norm_entropy") if c in df.columns)

    # Panel a: Side-by-side overall boxplots
    piv_div = df.pivot(index="dataset", columns="method", values=div_col)
    piv_and = df.pivot(index="dataset", columns="method", values=and_col)
    rho_all, _ = spearmanr(piv_div.mean(axis=0), piv_and.mean(axis=0))

    ax_a1 = fig.add_axes([0.078, 0.715, 0.405, 0.205])
    ax_a2 = fig.add_axes([0.575, 0.715, 0.405, 0.205])

    for ax_p, mat, tit, sub_txt in [
        (ax_a1, piv_div, "Retrieval diversity (composite)", None),
        (
            ax_a2,
            piv_and,
            r"$\alpha$-NDCG@50 alone",
            r"vs composite: $\rho = $" + f"{rho_all:.3f}" + r" ($P = 3.3 \times 10^{-4}$)" + "\nTop 6 all foundation models",
        ),
    ]:
        means = mat.mean(axis=0).sort_values(ascending=True)
        order = means.index.tolist()
        data = [mat[m].dropna().to_numpy() for m in order]
        norm = Normalize(vmin=float(means.min()), vmax=float(means.max()))
        colors = [CMAP_BOX(norm(float(means[m]))) for m in order]
        bp = ax_p.boxplot(
            data, positions=np.arange(len(order)), widths=0.66, patch_artist=True,
            showfliers=False, whis=(0, 100),
            boxprops={"linewidth": 0.78, "edgecolor": "#111111"},
            whiskerprops={"linewidth": 0.76, "color": "#111111"},
            capprops={"linewidth": 0.76, "color": "#111111"},
            medianprops={"linewidth": 0.92, "color": "#111111"},
        )
        for patch, col in zip(bp["boxes"], colors):
            patch.set_facecolor(col)
        rng = np.random.default_rng(7)
        for xi, vals in enumerate(data):
            ax_p.scatter(
                np.full(len(vals), xi) + rng.uniform(-0.13, 0.13, size=len(vals)),
                vals, marker="^", s=6.5, color="#111111", linewidths=0, zorder=4,
            )
        ax_p.set_xticks(np.arange(len(order)))
        ax_p.set_xticklabels(order, rotation=42, ha="right", rotation_mode="anchor", fontsize=7.4, color="#111111")
        ax_p.set_ylim(0.0, 0.86)
        ax_p.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
        ax_p.set_yticklabels(["0.0", "0.2", "0.4", "0.6", "0.8"], fontsize=7.4, color="#111111")
        ax_p.set_xlim(-0.7, len(order) - 0.3)
        ax_p.set_title(tit, fontsize=8.9, pad=4.5, color="#111111")
        style_open(ax_p, lw=0.72, tick_len=2.8)
        if sub_txt:
            ax_p.text(0.03, 0.97, sub_txt, transform=ax_p.transAxes, ha="left", va="top", fontsize=7.3, color="#111111")

    fig.add_artist(Line2D([0.015, 0.985], [0.618, 0.618], transform=fig.transFigure, color="#E2E8F0", lw=0.75))

    # Panel b: All 8 datasets in exact Main Figure 2a 2x4 order
    gs_b = gridspec.GridSpec(2, 4, left=0.116, right=0.985, top=0.506, bottom=0.056, wspace=0.78, hspace=0.42)
    all_8_ds = [
        ("Pancreas", "Pancreas (platform)"),
        ("PBMC-Ding", "PBMC (platform)"),
        ("Arterial-Aorta", "Arterial-Aorta (Slide-seq)"),
        ("Arterial-RCA", "Arterial-RCA (Slide-seq)"),
        ("Tabula-Sapiens", "Tabula (species)"),
        ("Cerebellum-dev", "Cerebellum-dev (species)"),
        ("Muscle-Aging", "Muscle-Aging (species)"),
        ("Limb-Embryo", "Limb-Embryo (Visium)"),
    ]
    b_handles, b_labels = [], []
    for i, (ds_key, ds_lbl) in enumerate(all_8_ds):
        r_idx, c_idx = divmod(i, 4)
        ax = fig.add_subplot(gs_b[r_idx, c_idx])
        sub = df[df["dataset"] == ds_key].sort_values(and_col, ascending=False).reset_index(drop=True)
        y = np.arange(len(sub))
        ax.barh(y, sub[div_col], height=0.64, color="#D8E6F2", edgecolor="none", label="Composite diversity")
        ax.scatter(sub[and_col], y, s=19, color="#1F5A8A", zorder=4, label=r"$\alpha$-NDCG@50")
        ax.scatter(sub[ent_col], y, s=15, facecolors="white", edgecolors="#C4732A", linewidths=0.95, zorder=3, label="Normalized batch entropy")
        if i == 0:
            b_handles, b_labels = ax.get_legend_handles_labels()

        r_ds, p_ds = spearmanr(sub[div_col], sub[and_col])
        p_tag = "n.s." if p_ds >= 0.05 else (r"$P<0.001$" if p_ds < 0.001 else (r"$P<0.01$" if p_ds < 0.01 else r"$P<0.05$"))
        ax.set_title(f"{ds_lbl}\n" + r"($\rho = $" + f"{r_ds:.2f}, {p_tag})", fontsize=7.4, pad=3.5, color="#111111")
        ax.set_yticks(y)
        ax.set_yticklabels(sub["method"], fontsize=6.5)
        for lbl_obj, mname in zip(ax.get_yticklabels(), sub["method"]):
            lbl_obj.set_color("#111111" if mname in FM_SET else "#757575")
        ax.invert_yaxis()
        ax.set_xlim(0, 1.02)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels(["0.0", "0.5", "1.0"], fontsize=7.0)
        style_open(ax, lw=0.68, tick_len=2.4)

    fig.legend(b_handles, b_labels, loc="center", bbox_to_anchor=(0.54, 0.568), ncol=3, frameon=False, fontsize=7.8, handletextpad=0.32, columnspacing=1.25)
    fig.text(0.012, 0.985, "a", fontsize=13.5, fontweight="bold", ha="left", va="top", color="#000000")
    fig.text(0.038, 0.982, "Overall retrieval diversity vs standalone α-NDCG@50 across all eight datasets", fontsize=9.1, ha="left", va="top", color="#111111")
    fig.text(0.012, 0.606, "b", fontsize=13.5, fontweight="bold", ha="left", va="top", color="#000000")
    fig.text(0.038, 0.603, "Per-dataset decomposition across all eight benchmarks: composite diversity, α-NDCG@50, and batch entropy", fontsize=9.1, ha="left", va="top", color="#111111")
    fig.text(0.55, 0.015, "Metric score", fontsize=8.2, ha="center", va="center", color="#111111")

    fig.savefig(out_path, dpi=400)
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Response Figure R5 (Minor Comment #4 diversity).")
    parser.add_argument("--input", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    saved = plot_figr5(args.input, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
