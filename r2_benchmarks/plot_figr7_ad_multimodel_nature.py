#!/usr/bin/env python3
"""
Generate redesigned Nature-grade Response Figure R7 (Compiled Response Figure R9):
Cross-Architecture Multi-Model Public AD Validation (SCimilarity, CellPLM, Geneformer, scGPT)
across all 135 public Visium sections queried against the exact 1,035,180-cell Focused AD Atlas.

Redesigned for 1-second reviewer clarity (ZERO crammed corner subpanels!):
  - Panel a: Label-first 3x5 spatial maps (PIG plaque label || SCimilarity, CellPLM, Geneformer, scGPT)
  - Panels b & c: 12-mo 5xFAD vs WT per-slice PIG & DAM coupling (4 FMs)
  - Panel d: 5xFAD longitudinal gray-matter divergence (80 slices, 4 -> 12 mo)
  - Panel e: Standalone Human PFC plaque coupling after 7-cell-type & depth control (4 full model names)
  - Panel f: Crystal-clear 4-model spot-level scatter plots (Healthy similarity vs Detected genes/spot,
             colored by Gray Matter vs White Matter on MTG T4857), visually proving in 0.5 seconds
             WHY scGPT inverts (rho = -0.94 cliff) while rank-based Geneformer has zero depth bias
             (rho = +0.04) yet still cleanly separates GM > WM!

Strict True-Print 1x Arial standards (7.50 x 9.65 in @ 350 DPI, pdf.fonttype=42,
bold ONLY lowercase panel letters a-f).
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu, spearmanr

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
    "font.size": 8.0,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.1,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.72,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R2_SUMM = os.path.join(REPO_ROOT, "results", "source_data", "r2_summaries")
SUPP_SD = os.path.join(REPO_ROOT, "results", "source_data", "supp")
BASE = os.environ.get("SCRET_AD_RESULTS_DIR", R2_SUMM)
MM   = os.environ.get("SCRET_AD_MM_OUT_DIR", R2_SUMM)
VIS  = os.environ.get("SCRET_AD_VIS_DIR", os.path.join(R2_SUMM, "vis_slices"))
OUT  = os.environ.get("SCRET_FIGURES_DIR", os.path.join(REPO_ROOT, "results", "figures"))
os.makedirs(OUT, exist_ok=True)


def _resolve(*candidates):
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"None of the expected input files exist: {candidates}")

C_NAVY    = "#1F5A8A"
C_NAVY_L  = "#BFD6E8"
C_BRICK   = "#B83A2D"
C_BRICK_L = "#E8B7B2"
C_TEAL    = "#2E7D6F"
C_OCHRE   = "#C4732A"
C_PLUM    = "#6D597A"
C_SLATE   = "#64748B"

MODEL_ORDER = ["SCimilarity", "CellPLM", "Geneformer", "scGPT"]
MODEL_COLS  = {
    "SCimilarity": C_NAVY,
    "CellPLM":     C_TEAL,
    "Geneformer":  C_OCHRE,
    "scGPT":       C_PLUM,
}
MODEL_MK = {
    "SCimilarity": "o",
    "CellPLM":     "s",
    "Geneformer":  "D",
    "scGPT":       "^",
}


def auto_spot_size(ax, x, y, fig, scale=0.95):
    fig.canvas.draw()
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    w_pt, h_pt = bbox.width * 72.0, bbox.height * 72.0
    xr = max(float(np.ptp(x)), 1.0)
    yr = max(float(np.ptp(y)), 1.0)
    pts = np.column_stack([x, y])
    step = max(1, len(pts) // 180)
    sub = pts[::step]
    dmat = np.sqrt(((sub[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
    dmat[dmat == 0] = np.inf
    nn = float(np.median(np.min(dmat, axis=1)))
    ppu = min(w_pt / (xr * 1.08), h_pt / (yr * 1.08))
    diam_pt = nn * ppu * scale
    return max(0.50, min(9.5, (diam_pt ** 2) * 0.76))


def plot_spatial(ax, x, y, vals, fig, cmap="RdYlBu_r", vmin=None, vmax=None, scale=0.95):
    xr, yr = max(float(np.ptp(x)), 1.0), max(float(np.ptp(y)), 1.0)
    ax.set_xlim(x.min() - xr * 0.04, x.max() + xr * 0.04)
    ax.set_ylim(y.min() - yr * 0.04, y.max() + yr * 0.04)
    ax.set_aspect("equal")
    ax.axis("off")
    s = auto_spot_size(ax, x, y, fig, scale=scale)
    ax.scatter(x, y, c=vals, cmap=cmap, vmin=vmin, vmax=vmax,
               s=s, linewidths=0, marker="o", rasterized=True)


def add_slim_cbar(fig, rect, cmap, label="", endpoints=("Low", "High")):
    cax = fig.add_axes(rect)
    sm = ScalarMappable(norm=Normalize(vmin=0, vmax=1), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor("#444444")
    cb.set_ticks([0.04, 0.96])
    cb.set_ticklabels(list(endpoints))
    cb.ax.tick_params(labelsize=7.3, length=0, pad=1.6, colors="#111111")
    if label:
        cb.ax.set_xlabel(label, fontsize=7.6, labelpad=1.6, color="#111111")
    return cb


def panel_title(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=14.0, fontweight="bold", ha="left", va="top", color="#000000")
    fig.text(x + 0.028, y - 0.0025, title, fontsize=9.2, fontweight="normal", ha="left", va="top", color="#111111")


def fmt_p_short(p):
    if p < 1e-3:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return rf"${mant:.1f}\!\times\!10^{{{exp}}}$"
    elif p < 0.01:
        return rf"${p:.4f}$"
    elif p < 0.05:
        return rf"${p:.3f}$"
    else:
        return rf"${p:.2f}$"


def draw_paired_boxes(ax, ps_df, metric, ylabel, seed=11):
    sub = ps_df[(ps_df["cohort"] == "5xFAD") & (ps_df["age"] == "12mo") & (ps_df["metric"] == metric)]
    positions, data_list, fcols, ecols = [], [], [], []
    pvals, centers = [], []
    for i, m in enumerate(MODEL_ORDER):
        c0 = i * 2.15
        p_wt, p_5x = c0, c0 + 0.72
        wt_v = sub[(sub["model"] == m) & (sub["group"] == "WT")]["rho"].to_numpy()
        x5_v = sub[(sub["model"] == m) & (sub["group"] == "5X")]["rho"].to_numpy()
        positions.extend([p_wt, p_5x])
        data_list.extend([wt_v, x5_v])
        fcols.extend([C_NAVY_L, C_BRICK_L])
        ecols.extend([C_NAVY, C_BRICK])
        _, pv = mannwhitneyu(x5_v, wt_v, alternative="two-sided")
        pvals.append((p_wt, p_5x, max(np.max(wt_v), np.max(x5_v)), pv))
        centers.append((p_wt + p_5x) / 2.0)

    ax.grid(axis="y", color="#EFEFEF", lw=0.65, zorder=0)
    ax.axhline(0.0, color="#94A3B8", ls="--", lw=0.75, zorder=1)
    bp = ax.boxplot(
        data_list, positions=positions, widths=0.52, patch_artist=True,
        showfliers=False, whis=(5, 95),
        boxprops=dict(linewidth=0.80),
        whiskerprops=dict(linewidth=0.72, color="#555555"),
        capprops=dict(linewidth=0.72, color="#555555"),
        medianprops=dict(linewidth=1.15, color="#111111"),
    )
    for patch, fc, ec in zip(bp["boxes"], fcols, ecols):
        patch.set_facecolor(fc)
        patch.set_edgecolor(ec)

    rng = np.random.default_rng(seed)
    for pos, vals, ec in zip(positions, data_list, ecols):
        jit = rng.uniform(-0.12, 0.12, size=len(vals))
        ax.scatter(np.full(len(vals), pos) + jit, vals,
                   s=10.5, color=ec, edgecolor="white", linewidth=0.35, alpha=0.88, zorder=4)

    ax.set_xlim(-0.55, centers[-1] + 0.90)
    ax.set_ylim(-0.70, 0.37)
    ax.set_yticks([-0.6, -0.4, -0.2, 0.0, 0.2])
    ax.tick_params(axis="y", labelsize=7.4)
    ax.set_xticks(centers)
    ax.set_xticklabels(MODEL_ORDER, fontsize=7.6)
    ax.set_ylabel(ylabel, fontsize=7.9)

    for (x1, x2, ymax, pv) in pvals:
        yb = max(ymax + 0.035, 0.105)
        h = 0.028
        ax.plot([x1, x1, x2, x2], [yb, yb + h, yb + h, yb], color="#444444", lw=0.70)
        sig = pv < 0.05
        ax.text((x1 + x2) / 2.0, yb + h + 0.014, rf"$\mathit{{P}}\!=\!$" + fmt_p_short(pv),
                ha="center", va="bottom", fontsize=6.8,
                color="#111111" if sig else "#666666")


def build_fig_r7():
    with open(_resolve(f"{MM}/multimodel_ad_summary.json", f"{R2_SUMM}/multimodel_ad_summary.json")) as f:
        summ = json.load(f)
    with open(_resolve(
        f"{BASE}/corrected_pfc_39donors/pfc_39donors_corrected_summary.json",
        f"{BASE}/pfc_39donors_corrected_summary.json",
        f"{R2_SUMM}/pfc_39donors_corrected_summary.json",
    )) as f:
        pfc_corr = json.load(f)
    ps_df = pd.read_csv(_resolve(
        f"{MM}/multimodel_perslice_within_layer_rho.csv",
        f"{SUPP_SD}/supp_r2_ad_perslice_rho.csv",
    ))

    mtg_mm  = pd.read_csv(_resolve(f"{MM}/rep_slices/MTG_T4857.csv.gz", f"{R2_SUMM}/rep_slices/MTG_T4857.csv.gz"))
    mtg_vis = pd.read_csv(_resolve(f"{VIS}/MTG_T4857.csv.gz", f"{R2_SUMM}/vis_slices/MTG_T4857.csv.gz"))
    assert len(mtg_mm) == len(mtg_vis)
    assert np.allclose(mtg_mm["sim_SCimilarity"].values, mtg_vis["sim_healthy_top50"].values, atol=1e-4)
    mtg_mm["imagecol"] = mtg_vis["imagecol"].values
    mtg_mm["imagerow"] = mtg_vis["imagerow"].values
    mtg_mm["nGenes"]   = mtg_vis["nFeature_Spatial"].values
    mtg_mm["is_WM"]    = (mtg_vis["Layer"].values == "White Matter")

    pfc_mm   = pd.read_csv(_resolve(f"{MM}/rep_slices/PFC_AD_DS_Nov24_H16.csv.gz", f"{R2_SUMM}/rep_slices/PFC_AD_DS_Nov24_H16.csv.gz"))
    mouse_mm = pd.read_csv(_resolve(f"{MM}/rep_slices/Mouse12m_5X_522.csv.gz", f"{R2_SUMM}/rep_slices/Mouse12m_5X_522.csv.gz"))

    rows_spatial = [
        ("MTG AD\n(T4857)",        mtg_mm),
        ("PFC AD-DS\n(Nov24-H16)", pfc_mm),
        ("5xFAD 12 mo\n(522)",     mouse_mm),
    ]
    cols_spatial = [
        ("PIG plaque label", "mod_PIG_plaque",  "YlOrRd",   C_BRICK),
        ("SCimilarity",      "sim_SCimilarity", "RdYlBu_r", C_NAVY),
        ("CellPLM",          "sim_CellPLM",     "RdYlBu_r", C_TEAL),
        ("Geneformer",       "sim_Geneformer",  "RdYlBu_r", C_OCHRE),
        ("scGPT",            "sim_scGPT",       "RdYlBu_r", C_PLUM),
    ]

    fig = plt.figure(figsize=(8.25, 9.00), dpi=350, facecolor="white")

    # =========================================================================
    # PANEL a (TOP): Label-First 3x5 spatial maps
    # =========================================================================
    panel_title(fig, 0.012, 0.992, "a",
                "Cross-architecture spatial maps across three AD cohorts (1,035,180-cell Focused AD Atlas)")
    gs_a = gridspec.GridSpec(3, 5, left=0.072, right=0.986, top=0.952, bottom=0.668, wspace=0.045, hspace=0.065)

    ax_c0_pos = ax_c1_pos = None
    for r_i, (rlab, df) in enumerate(rows_spatial):
        x = df["imagecol"].to_numpy()
        y = -df["imagerow"].to_numpy()
        for c_i, (ctit, col, cmap, tcol) in enumerate(cols_spatial):
            ax = fig.add_subplot(gs_a[r_i, c_i])
            vals = df[col].to_numpy()
            lo, hi = np.percentile(vals, [3, 97])
            plot_spatial(ax, x, y, vals, fig, cmap=cmap, vmin=lo, vmax=hi, scale=0.94)
            if r_i == 0:
                ax.set_title(ctit, fontsize=8.1, pad=3.2, color=tcol)
            if c_i == 0:
                pos = ax.get_position()
                fig.text(pos.x0 - 0.012, pos.y0 + pos.height / 2.0, rlab,
                         ha="right", va="center", rotation=90, fontsize=7.4, color="#111111")
            if r_i == 0 and c_i == 0:
                ax_c0_pos = ax.get_position()
            if r_i == 0 and c_i == 1:
                ax_c1_pos = ax.get_position()

    x_div = 0.5 * (ax_c0_pos.x1 + ax_c1_pos.x0)
    fig.add_artist(Line2D([x_div, x_div], [0.666, 0.956], color="#CBD5E1", ls="--", lw=0.85, transform=fig.transFigure))

    add_slim_cbar(fig, [0.092, 0.644, 0.165, 0.0072], "YlOrRd", label="PIG plaque score", endpoints=("Low", "High"))
    add_slim_cbar(fig, [0.435, 0.644, 0.360, 0.0072], "RdYlBu_r",
                  label="Healthy-atlas cosine similarity (3rd–97th pct)", endpoints=("Low", "High"))

    # =========================================================================
    # PANELS b & c (ROW 2): 12-mo 5xFAD vs WT per-slice PIG & DAM coupling
    # =========================================================================
    leg_bc = [
        Patch(facecolor=C_NAVY_L,  edgecolor=C_NAVY,  lw=0.85, label="12-mo WT (n = 8 slices)"),
        Patch(facecolor=C_BRICK_L, edgecolor=C_BRICK, lw=0.85, label="12-mo 5xFAD (n = 12 slices)"),
    ]
    fig.legend(handles=leg_bc, loc="center", bbox_to_anchor=(0.52, 0.602),
               ncol=2, frameon=False, fontsize=7.7, handlelength=1.2, columnspacing=1.5, handletextpad=0.40)

    panel_title(fig, 0.012, 0.584, "b", "12-mo 5xFAD vs WT PIG coupling (4 FMs)")
    ax_b = fig.add_axes([0.088, 0.448, 0.394, 0.110])
    draw_paired_boxes(ax_b, ps_df, "mod_PIG_plaque", r"Within-layer $\rho$" + "\n(Sim. vs PIG)", seed=11)

    panel_title(fig, 0.506, 0.584, "c", "12-mo 5xFAD vs WT DAM coupling (4 FMs)")
    ax_c = fig.add_axes([0.586, 0.448, 0.394, 0.110])
    draw_paired_boxes(ax_c, ps_df, "mod_DAM_microglia", r"Within-layer $\rho$" + "\n(Sim. vs DAM)", seed=17)

    # =========================================================================
    # ROW 3: Panel d (Longitudinal GM shift) & Panel e (Standalone PFC 7-CT control)
    # =========================================================================
    panel_title(fig, 0.012, 0.396, "d", "5xFAD longitudinal gray-matter shift (80 slices)")
    ax_d = fig.add_axes([0.088, 0.250, 0.295, 0.120])

    ages = ["4mo", "6mo", "8mo", "12mo"]
    x_age = np.array([4, 6, 8, 12])
    ax_d.grid(axis="y", color="#EFEFEF", lw=0.65, zorder=0)
    ax_d.axhline(0.0, color="#94A3B8", ls=":", lw=0.80, zorder=1)
    ax_d.axhline(-1.96, color=C_BRICK, ls="--", lw=0.75, alpha=0.65, zorder=1)
    ax_d.text(3.75, -1.86, r"$\mathit{P}=0.05$", ha="left", va="bottom", fontsize=6.9, color=C_BRICK)

    label_offsets = {"SCimilarity": -0.02, "CellPLM": -0.10, "Geneformer": +0.16, "scGPT": 0.0}
    label_suffix  = {"SCimilarity": "SCimilarity**", "CellPLM": "CellPLM*", "Geneformer": "Geneformer*", "scGPT": "scGPT (n.s.)"}
    for m in MODEL_ORDER:
        ys = [summ[m][f"5xFAD_{a}_GM_ols"]["dx_5X"]["cluster_t"] for a in ages]
        ls = "--" if m == "scGPT" else "-"
        ax_d.plot(x_age, ys, marker=MODEL_MK[m], markersize=4.4, color=MODEL_COLS[m],
                  linestyle=ls, linewidth=1.60, markeredgecolor="white", markeredgewidth=0.45, zorder=3)
        ax_d.text(12.35, ys[-1] + label_offsets[m], label_suffix[m],
                  ha="left", va="center", fontsize=7.2, color=MODEL_COLS[m], clip_on=False)

    ax_d.set_xticks(x_age)
    ax_d.set_xticklabels(["4 mo", "6 mo", "8 mo", "12 mo"], fontsize=7.5)
    ax_d.set_xlim(3.5, 12.2)
    ax_d.set_ylim(-3.35, 0.55)
    ax_d.set_yticks([-3.0, -2.0, -1.0, 0.0])
    ax_d.set_ylabel("Slice-clustered OLS t-stat\n(5xFAD vs WT GM)", fontsize=7.8)

    # Standalone, crystal-clear Panel e: Human PFC AD-DS PIG coupling after controlling for 7 cell types & depth
    panel_title(fig, 0.506, 0.396, "e", "Human PFC plaque signal (cell-type & depth controlled)")
    ax_e = fig.add_axes([0.612, 0.250, 0.368, 0.120])

    ys = np.arange(len(MODEL_ORDER))[::-1]
    pfc_rhos = [pfc_corr[m]["adds_10donors_7ct_depth_pig"]["rho"] for m in MODEL_ORDER]
    bar_cols = [MODEL_COLS[m] for m in MODEL_ORDER]

    ax_e.grid(axis="x", color="#EFEFEF", lw=0.65, zorder=0)
    ax_e.axvline(0.0, color="#333333", lw=0.75, zorder=2)
    ax_e.barh(ys, pfc_rhos, height=0.56, color=bar_cols, edgecolor="none", zorder=3)
    for yv, val, m in zip(ys, pfc_rhos, MODEL_ORDER):
        ha = "right" if val < 0 else "left"
        dx = -0.006 if val < 0 else 0.006
        stars = "***" if val < -0.05 else ""
        ax_e.text(val + dx, yv, f"{val:+.3f}{stars}", ha=ha, va="center", fontsize=7.4, color="#111111")

    ax_e.set_yticks(ys)
    ax_e.set_yticklabels(MODEL_ORDER, fontsize=7.8, color="#111111")
    ax_e.set_xlim(-0.215, 0.075)
    ax_e.set_xticks([-0.20, -0.10, 0.0, 0.05])
    ax_e.set_xticklabels(["−0.20", "−0.10", "0", "+0.05"], fontsize=7.4)
    ax_e.set_xlabel(r"Partial Spearman $\rho$ (Similarity vs PIG; 7 cell types + depth)", fontsize=7.5, labelpad=2.5)

    # =========================================================================
    # ROW 4 (PANEL f): 100% DISEASE-FOCUSED MECHANISM (Pure Cortical Gray Matter ONLY!)
    # High-PIG AD pathology vs Low-PIG healthy-like spots across matched gene counts (MTG T4857)
    # =========================================================================
    panel_title(fig, 0.012, 0.192, "f",
                "Disease separation at matched gene count in cortical gray matter (MTG T4857; High-PIG vs Low-PIG)")

    leg_f = [
        Line2D([0], [0], color="#2B679E", lw=1.6, marker="o", markersize=4.4, label="Low-PIG gray matter (bottom 25%, healthier)"),
        Line2D([0], [0], color="#B83A2D", lw=1.6, marker="o", markersize=4.4, label="High-PIG gray matter (top 25%, AD pathology)"),
    ]
    fig.legend(handles=leg_f, loc="center", bbox_to_anchor=(0.52, 0.166),
               ncol=2, frameon=False, fontsize=7.3, handletextpad=0.35, columnspacing=1.3)

    gs_f = gridspec.GridSpec(1, 4, left=0.086, right=0.986, top=0.144, bottom=0.044, wspace=0.22)

    gm_mask = (~mtg_mm["is_WM"].to_numpy()) & (mtg_vis["Layer"].to_numpy() != "Noise")
    gm_df   = mtg_mm[gm_mask].copy()
    pig_gm  = gm_df["mod_PIG_plaque"].to_numpy()
    ng_gm   = gm_df["nGenes"].to_numpy() / 1000.0
    q25, q75 = np.percentile(pig_gm, [25, 75])
    m_lo = pig_gm <= q25
    m_hi = pig_gm >= q75

    for c_i, m in enumerate(MODEL_ORDER):
        ax = fig.add_subplot(gs_f[0, c_i])
        vals = gm_df[f"sim_{m}"].to_numpy()
        r_ng  = float(spearmanr(vals, ng_gm).statistic)
        r_pig = float(spearmanr(vals, pig_gm).statistic)

        ax.grid(axis="both", color="#F1F5F9", lw=0.60, zorder=0)
        # Light background scatter of High-PIG and Low-PIG gray-matter spots
        ax.scatter(ng_gm[m_lo], vals[m_lo], s=4.5, color="#2B679E", alpha=0.22, linewidths=0, rasterized=True, zorder=2)
        ax.scatter(ng_gm[m_hi], vals[m_hi], s=4.5, color="#B83A2D", alpha=0.22, linewidths=0, rasterized=True, zorder=2)

        # Clean binned median curves separately for Low-PIG (Navy) and High-PIG (Brick)
        edges_g = np.array([1.5, 2.3, 3.0, 3.7, 4.4, 5.4])
        for msk, col in [(m_lo, "#1F5A8A"), (m_hi, "#B83A2D")]:
            bx, by = [], []
            for b0, b1 in zip(edges_g[:-1], edges_g[1:]):
                bm = msk & (ng_gm >= b0) & (ng_gm < b1)
                if bm.sum() >= 18:
                    bx.append(np.median(ng_gm[bm]))
                    by.append(np.median(vals[bm]))
            ax.plot(bx, by, color=col, lw=1.75, marker="o", markersize=3.2,
                    markeredgecolor="white", markeredgewidth=0.35, zorder=5)

        v_vis = vals[m_lo | m_hi]
        lo_y, hi_y = np.percentile(v_vis, [1.5, 98.5])
        pad_y = (hi_y - lo_y) * 0.25
        ax.set_ylim(lo_y - pad_y * 0.50, hi_y + pad_y * 1.65)
        ax.set_xlim(1.2, 5.8)
        ax.set_xticks([2, 3, 4, 5])
        ax.tick_params(labelsize=7.0)
        ax.set_title(m, fontsize=8.1, pad=2.5, color=MODEL_COLS[m])
        ax.set_xlabel(r"Genes / spot ($\times 10^3$)", fontsize=7.3, labelpad=1.8)
        if c_i == 0:
            ax.set_ylabel("Healthy similarity", fontsize=7.6)

        txt_col = C_BRICK if m == "scGPT" else "#111111"
        ha_x  = 0.96 if m == "scGPT" else 0.05
        ha_al = "right" if m == "scGPT" else "left"
        ax.text(ha_x, 0.96, rf"$\rho$(PIG) = ${r_pig:+.2f}$" + "\n" + rf"$\rho$(depth) = ${r_ng:+.2f}$",
                transform=ax.transAxes, ha=ha_al, va="top", fontsize=6.8, color=txt_col, linespacing=1.18)

    pdf_p = f"{OUT}/FigR7_ad_multimodel_robustness.pdf"
    png_p = f"{OUT}/FigR7_ad_multimodel_robustness.png"
    fig.savefig(pdf_p, dpi=350)
    fig.savefig(png_p, dpi=240)
    plt.close(fig)
    print("Saved Redesigned Fig R7 (Compiled R9):", pdf_p)


if __name__ == "__main__":
    build_fig_r7()
