#!/usr/bin/env python3
"""
Generate minimalist, ultra-clean Nature-grade Response Figure R4 (FigR3_merfish_295_decomposition).
All panels a-g uniformly show the 100k stratified full Focused AD Atlas (all 8 studies, 9 cell types):
  a-d: Controlled spatial maps on ADHC1 hippocampal MERFISH (35,692 cells, 7 lineages):
       (a) Ground truth, (b) SCimilarity (full-gene ref), (c) SCimilarity (291-gene ref), (d) PCA (291-gene ref).
  e-f: Side-by-side 3-stage trajectories (Full-gene snRNA -> 291-gene snRNA -> ADHC1 MERFISH):
       (e) Asymmetric full-gene reference, (f) Symmetric 291-gene reference across all 6 models.
  g:   Clean 3-factor telescoping accuracy drop bar chart (blue: intrinsic panel loss,
       orange: cross-modality & cohort shift, red: extra asymmetric-reference penalty).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = os.environ.get("SCRET_MERFISH_DIR", str(REPO_ROOT / "results/source_data/r2_summaries"))
OUT = os.environ.get("SCRET_FIGURES_DIR", str(REPO_ROOT / "results/figures"))
os.makedirs(OUT, exist_ok=True)

LINEAGE_PAL = {
    "Oligodendrocyte": "#2E7D6F",
    "Neuron":          "#1F5A8A",
    "Microglia":       "#C4732A",
    "Astrocyte":       "#B83A2D",
    "Endothelial":     "#6D28D9",
    "OPC":             "#7CB342",
    "Pericyte":        "#9E9E9E",
}
LINEAGE_ORDER = ["Oligodendrocyte", "Neuron", "Microglia", "Astrocyte", "Endothelial", "OPC", "Pericyte"]


def main():
    df = pd.read_csv(f"{BASE}/merfish_295_control_results_v5_complete.csv")
    sp_df = pd.read_csv(f"{BASE}/ADHC1_spatial_predictions_100k_v2.csv.gz")

    fig = plt.figure(figsize=(7.50, 7.65), dpi=400, facecolor="white")

    # =========================================================================
    # Band 1 (Top): Panels a-d — 4 Controlled ADHC1 Hippocampal Spatial Maps
    # =========================================================================
    gs_sp = gridspec.GridSpec(1, 4, left=0.012, right=0.978, top=0.916, bottom=0.692, wspace=0.035)
    x = sp_df["center_x"].to_numpy()
    y = sp_df["center_y"].to_numpy()
    xr, yr = np.ptp(x), np.ptp(y)
    pad = 0.03

    z_order_rank = {ct: i for i, ct in enumerate(["Oligodendrocyte", "Neuron", "Astrocyte", "Microglia", "OPC", "Endothelial", "Pericyte"])}

    sp_specs = [
        ("gt_celltype",           "a", "ADHC1 ground truth\n(35,692 cells, 7 lineages)"),
        ("pred_scim_100k_asym",   "b", "SCimilarity (full-gene ref)\nVoteAcc 57.2% (Oligo 32.7%)"),
        ("pred_scim_100k_sym291", "c", "SCimilarity (291-gene ref)\nVoteAcc 79.6% (Oligo 96.7%)"),
        ("pred_pca_100k",         "d", "PCA (291-gene ref)\nVoteAcc 81.1% (Oligo 94.0%)"),
    ]
    for i, (col, let, tit) in enumerate(sp_specs):
        ax = fig.add_subplot(gs_sp[0, i])
        labels = sp_df[col].astype(str).to_numpy()
        order = np.argsort([z_order_rank.get(v, 99) for v in labels])
        cols = [LINEAGE_PAL.get(labels[idx], "#BBBBBB") for idx in order]
        ax.scatter(x[order], y[order], c=cols, s=0.52, linewidths=0, marker="o", alpha=0.90, rasterized=True)
        ax.set_xlim(x.min() - xr * pad, x.max() + xr * pad)
        ax.set_ylim(y.min() - yr * pad, y.max() + yr * pad)
        ax.set_aspect("equal")
        ax.axis("off")

        if i == 0:
            sb_x1 = x.max() - xr * 0.04
            sb_x0 = sb_x1 - 1000.0
            sb_y = y.min() + yr * 0.03
            ax.plot([sb_x0, sb_x1], [sb_y, sb_y], color="#111111", lw=1.6, solid_capstyle="butt")
            ax.text((sb_x0 + sb_x1) / 2.0, sb_y + yr * 0.032, "1 mm", ha="center", va="bottom", fontsize=7.5, color="#111111")

        pos = ax.get_position()
        fig.text(pos.x0, 0.985, let, fontsize=13.5, fontweight="bold", ha="left", va="top", color="#000000")
        fig.text(pos.x0 + 0.021, 0.982, tit, fontsize=7.6, fontweight="normal", ha="left", va="top", color="#111111", linespacing=1.22)

    leg_lin = [Line2D([0], [0], marker="o", color="w", markerfacecolor=LINEAGE_PAL[ct],
                      markersize=6.0, label=ct) for ct in LINEAGE_ORDER]
    fig.legend(handles=leg_lin, loc="center", bbox_to_anchor=(0.502, 0.672),
               ncol=7, frameon=False, fontsize=7.7, handletextpad=0.18, columnspacing=0.60)

    # =========================================================================
    # Band 2 (Middle): Panels e & f — Clean Asymmetric vs Symmetric Trajectories
    # =========================================================================
    ax_e = fig.add_axes([0.095, 0.382, 0.388, 0.214])
    ax_f = fig.add_axes([0.568, 0.382, 0.408, 0.214])

    def get_val(st, mod, qc, metric="Acc_Composite"):
        return float(df[(df["setting"] == st) & (df["model"] == mod) & (df["query_condition"] == qc)][metric].iloc[0])

    xs = [0, 1, 2]
    x_tick_lbls = ["Full-gene\nsnRNA-seq", "291-gene\nsnRNA-seq", "ADHC1\nMERFISH"]

    # Panel e: Asymmetric full-gene reference (3 clean FM lines, unified reference, zero 100k/1M clutter)
    asym_specs = [
        ("scGPT-human",        "scGPT",       "#C4732A", "D", "-"),
        ("SCimilarity",        "SCimilarity", "#2E7D6F", "^", "-"),
        ("Geneformer-12L-30M", "Geneformer",  "#B83A2D", "v", "-"),
    ]
    for mod, lbl, col, mk, ls in asym_specs:
        vals = [get_val("Stratified_100k_Atlas", mod, "sc_inhouse_Full"),
                get_val("Stratified_100k_Atlas", mod, "sc_inhouse_panel_291g"),
                get_val("Stratified_100k_Atlas", mod, "ADHC1_MERFISH_295g")]
        ax_e.plot(xs, vals, color=col, marker=mk, ls=ls, lw=1.80, ms=5.4,
                  markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        ax_e.text(2.08, vals[2], lbl, fontsize=7.8, color=col, va="center", ha="left")

    ax_e.axvspan(0.0, 1.0, color="#F3F6FA", zorder=0)
    ax_e.text(0.50, 0.215, "Ref–query gene\nmismatch", ha="center", va="bottom",
              fontsize=7.4, color="#5A6A7A", style="italic")

    # Panel f: Symmetric 291-gene reference (all 6 models, clean names, NO FM/TM tags, NO trailing numbers)
    sc_asym = [get_val("Stratified_100k_Atlas", "SCimilarity", "sc_inhouse_Full"),
               get_val("Stratified_100k_Atlas", "SCimilarity", "sc_inhouse_panel_291g"),
               get_val("Stratified_100k_Atlas", "SCimilarity", "ADHC1_MERFISH_295g")]
    ax_f.plot(xs, sc_asym, color="#BDBDBD", ls=":", lw=1.35, zorder=1)
    ax_f.text(2.08, sc_asym[2] - 0.055, "SCimilarity (full-gene ref)", fontsize=7.1, color="#777777", va="center", ha="left")
    ax_f.plot([2.03, 2.07], [sc_asym[2], sc_asym[2] - 0.050], color="#AAAAAA", lw=0.65, zorder=1)

    sym_specs = [
        ("PCA",                "PCA",         "#1F5A8A", "o", "--", False),
        ("scGPT-human",        "scGPT",       "#C4732A", "D", "-",  True),
        ("LDVAE",              "LDVAE",       "#4F8EC4", "s", "--", False),
        ("scVI",               "scVI",        "#7A8B99", "^", "--", False),
        ("SCimilarity",        "SCimilarity", "#2E7D6F", "^", "-",  True),
        ("Geneformer-12L-30M", "Geneformer",  "#B83A2D", "v", "-",  True),
    ]
    sym_lbl_y = {
        "PCA":         0.945,
        "scGPT":       0.865,
        "LDVAE":       0.785,
        "scVI":        0.705,
        "SCimilarity": 0.625,
        "Geneformer":  0.545,
    }
    for mod, lbl, col, mk, ls, is_fm in sym_specs:
        v0 = get_val("Stratified_100k_Atlas", mod, "sc_inhouse_Full")
        if is_fm:
            v1 = get_val("Stratified_100k_Sym291", mod, "sc_inhouse_panel_291g")
            v2 = get_val("Stratified_100k_Sym291", mod, "ADHC1_MERFISH_291g")
        else:
            v1 = get_val("Stratified_100k_Atlas", mod, "sc_inhouse_panel_291g")
            v2 = get_val("Stratified_100k_Atlas", mod, "ADHC1_MERFISH_295g")
        vals = [v0, v1, v2]
        ax_f.plot(xs, vals, color=col, marker=mk, ls=ls, lw=1.75, ms=5.2,
                  markeredgecolor="white", markeredgewidth=0.5, zorder=4 if is_fm else 3)
        y_lbl = sym_lbl_y[lbl]
        if abs(y_lbl - v2) > 0.015:
            ax_f.plot([2.04, 2.13], [v2, y_lbl], color=col, lw=0.72, alpha=0.80, zorder=2)
            ax_f.text(2.15, y_lbl, lbl, fontsize=7.6, color=col, va="center", ha="left")
        else:
            ax_f.text(2.08, y_lbl, lbl, fontsize=7.6, color=col, va="center", ha="left")

    ax_f.annotate("", xy=(1.96, 0.760), xytext=(1.96, 0.533),
                  arrowprops=dict(arrowstyle="->", color="#2E7D6F", lw=1.20))
    ax_f.text(1.90, 0.692, "+0.25", ha="right", va="center", fontsize=7.5, color="#2E7D6F")

    ax_f.axvspan(1.0, 2.0, color="#FDF6EF", zorder=0)
    ax_f.text(1.48, 0.215, "Shared modality\n& cohort drop", ha="center", va="bottom",
              fontsize=7.4, color="#8C5828", style="italic")

    for ax_p, xmax in ((ax_e, 3.05), (ax_f, 3.45)):
        ax_p.set_axisbelow(True)
        ax_p.set_xticks(xs)
        ax_p.set_xticklabels(x_tick_lbls, fontsize=7.8)
        ax_p.set_xlim(-0.18, xmax)
        ax_p.set_ylim(0.18, 1.04)
        ax_p.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax_p.tick_params(axis="y", labelsize=7.8)
        ax_p.grid(axis="y", color="#EAEAEA", lw=0.65, zorder=0)
    ax_e.set_ylabel("Retrieval accuracy\n(5-metric composite)", fontsize=8.4)

    fig.text(0.015, 0.635, "e", fontsize=13.5, fontweight="bold", ha="left", va="top", color="#000000")
    fig.text(0.042, 0.632, "Asymmetric full-gene reference", fontsize=9.0, ha="left", va="top", color="#111111")
    fig.text(0.510, 0.635, "f", fontsize=13.5, fontweight="bold", ha="left", va="top", color="#000000")
    fig.text(0.537, 0.632, "Symmetric 291-gene reference", fontsize=9.0, ha="left", va="top", color="#111111")

    # =========================================================================
    # Band 3 (Bottom): Panel g — Minimalist Wide 3-Factor Accuracy Drop Bars
    # =========================================================================
    ax_g = fig.add_axes([0.155, 0.068, 0.815, 0.198])
    ax_g.set_axisbelow(True)

    bar_models = [
        ("PCA",                "PCA",         False),
        ("LDVAE",              "LDVAE",       False),
        ("scVI",               "scVI",        False),
        ("scGPT-human",        "scGPT",       True),
        ("SCimilarity",        "SCimilarity", True),
        ("Geneformer-12L-30M", "Geneformer",  True),
    ]
    d_panel, d_mod, d_asym, ylabs = [], [], [], []
    for mod, lbl, is_fm in bar_models:
        v0 = get_val("Stratified_100k_Atlas", mod, "sc_inhouse_Full")
        if is_fm:
            s1 = get_val("Stratified_100k_Sym291", mod, "sc_inhouse_panel_291g")
            s2 = get_val("Stratified_100k_Sym291", mod, "ADHC1_MERFISH_291g")
            a2 = get_val("Stratified_100k_Atlas",  mod, "ADHC1_MERFISH_295g")
            d_panel.append(v0 - s1)
            d_mod.append(s1 - s2)
            d_asym.append(s2 - a2)
        else:
            s1 = get_val("Stratified_100k_Atlas", mod, "sc_inhouse_panel_291g")
            s2 = get_val("Stratified_100k_Atlas", mod, "ADHC1_MERFISH_295g")
            d_panel.append(v0 - s1)
            d_mod.append(s1 - s2)
            d_asym.append(0.0)
        ylabs.append(lbl)

    yg = np.arange(len(bar_models))
    col_pan, col_mod, col_asy = "#1F5A8A", "#D27D2D", "#B83A2D"

    ax_g.barh(yg, d_panel, height=0.60, color=col_pan, edgecolor="none",
              label="Intrinsic 291-gene panel loss")
    ax_g.barh(yg, d_mod, left=d_panel, height=0.60, color=col_mod, edgecolor="none",
              label="Cross-modality & cohort shift")
    ax_g.barh(yg, d_asym, left=np.array(d_panel) + np.array(d_mod), height=0.60, color=col_asy, edgecolor="none",
              label="Extra loss from ref–query gene mismatch")

    ax_g.axhline(2.5, color="#D8D8D8", lw=0.8, ls="--", zorder=1)

    for i, (dp, dm, da) in enumerate(zip(d_panel, d_mod, d_asym)):
        if dp >= 0.06:
            ax_g.text(dp / 2.0, i, f"{dp:.2f}", ha="center", va="center", fontsize=7.6, color="white")
        if dm >= 0.06:
            ax_g.text(dp + dm / 2.0, i, f"{dm:.2f}", ha="center", va="center", fontsize=7.6, color="white")
        if da >= 0.06:
            ax_g.text(dp + dm + da / 2.0, i, f"+{da:.2f}", ha="center", va="center", fontsize=7.6, color="white")
        tot_all = dp + dm + da
        ax_g.text(tot_all + 0.012, i, f"−{tot_all:.2f}", ha="left", va="center", fontsize=7.8, color="#222222")

    ax_g.set_yticks(yg)
    ax_g.set_yticklabels(ylabs, fontsize=8.2)
    ax_g.invert_yaxis()
    ax_g.set_xlim(0.0, 0.78)
    ax_g.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    ax_g.set_xticklabels(["0.0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7"], fontsize=7.8)
    ax_g.spines["bottom"].set_bounds(0.0, 0.7)
    ax_g.set_xlabel("Drop in retrieval accuracy from full-gene snRNA-seq to ADHC1 MERFISH", fontsize=8.4)
    ax_g.xaxis.set_label_coords(0.35 / 0.78, -0.22)
    ax_g.grid(axis="x", color="#EEEEEE", lw=0.65, zorder=0)
    ax_g.legend(loc="upper center", bbox_to_anchor=(0.48, 1.19), ncol=3, frameon=False,
                fontsize=7.8, handlelength=1.0, handletextpad=0.35, columnspacing=1.2)

    fig.text(0.015, 0.326, "g", fontsize=13.5, fontweight="bold", ha="left", va="top", color="#000000")
    fig.text(0.042, 0.323, "Three-factor decomposition of MERFISH accuracy drop",
             fontsize=9.0, ha="left", va="top", color="#111111")

    pdf_p = f"{OUT}/FigR3_merfish_295_decomposition.pdf"
    png_p = f"{OUT}/FigR3_merfish_295_decomposition.png"
    fig.savefig(pdf_p, dpi=400)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    print(f"Saved ultra-clean minimalist Fig R4:\n  {pdf_p}\n  {png_p}")


if __name__ == "__main__":
    main()
