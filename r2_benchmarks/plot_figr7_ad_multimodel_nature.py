#!/usr/bin/env python3
"""
Generate Nature-grade Response Figure R7:
Cross-Architecture Multi-Model Public AD Validation (SCimilarity, CellPLM, Geneformer, scGPT)
across all 125 public Visium sections (352,993 spots) queried against the exact 1,035,180-cell
Focused AD Atlas (429,588 healthy NO reference cells).

Strict nature-scientific-figure-design True-Print 1x standards:
  - Canvas: 7.50 x 8.28 in @ 350 DPI (inserts at width=1.0\\linewidth on [!p] page, zero warnings)
  - 100% genuine macOS Arial across text & mathtext (pdf.fonttype = 42)
  - Bold ONLY lowercase panel letters a-e (14.0 pt); ALL titles/labels/ticks Regular weight
  - Pure #FFFFFF open canvas, muted Nature palette, zero boxed callouts, direct labels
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
from scipy.stats import mannwhitneyu

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
    "font.size": 8.0,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.72,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
BASE = os.environ.get("SCRET_AD_RESULTS_DIR", os.path.join(RESULTS_ROOT, "ad_validation"))
MM   = os.environ.get("SCRET_AD_MM_OUT_DIR", os.path.join(BASE, "multimodel"))
VIS  = os.path.join(BASE, "vis_slices")
OUT  = os.environ.get("SCRET_FIGURES_DIR", os.path.join(RESULTS_ROOT, "figures"))
os.makedirs(OUT, exist_ok=True)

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
# Verified MTG spot-depth correlations rho(sim_healthy_top50, nFeature_Spatial)
DEPTH_RHO_MTG = {
    "SCimilarity": +0.445,
    "CellPLM":     +0.737,
    "Geneformer":  +0.023,
    "scGPT":       -0.927,
}


def auto_spot_size(ax, x, y, fig, scale=0.95):
    fig.canvas.draw()
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    w_pt, h_pt = bbox.width * 72.0, bbox.height * 72.0
    xr = max(float(np.ptp(x)), 1.0)
    yr = max(float(np.ptp(y)), 1.0)
    pts = np.column_stack([x, y])
    sub = pts[np.linspace(0, len(pts) - 1, min(len(pts), 250), dtype=int)]
    dmat = np.sqrt(((sub[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
    dmat[dmat == 0] = np.inf
    nn = float(np.median(np.min(dmat, axis=1)))
    ppu = min(w_pt / (xr * 1.08), h_pt / (yr * 1.08))
    diam_pt = nn * ppu * scale
    return max(0.55, min(10.0, (diam_pt ** 2) * 0.76))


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
    cb.ax.tick_params(labelsize=7.5, length=0, pad=1.8, colors="#111111")
    if label:
        cb.ax.set_xlabel(label, fontsize=7.8, labelpad=1.8, color="#111111")
    return cb


def panel_title(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=14.0, fontweight="bold", ha="left", va="top", color="#000000")
    fig.text(x + 0.028, y - 0.003, title, fontsize=9.4, fontweight="normal", ha="left", va="top", color="#111111")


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
    pvals = []
    centers = []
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
        data_list,
        positions=positions,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        whis=(5, 95),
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
                   s=11.0, color=ec, edgecolor="white", linewidth=0.35, alpha=0.88, zorder=4)

    ax.set_xlim(-0.55, centers[-1] + 0.90)
    ax.set_ylim(-0.70, 0.37)
    ax.set_yticks([-0.6, -0.4, -0.2, 0.0, 0.2])
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_xticks(centers)
    ax.set_xticklabels(MODEL_ORDER, fontsize=7.8)
    ax.set_ylabel(ylabel, fontsize=8.2)

    for (x1, x2, ymax, pv) in pvals:
        yb = max(ymax + 0.035, 0.105)
        h = 0.028
        ax.plot([x1, x1, x2, x2], [yb, yb + h, yb + h, yb], color="#444444", lw=0.70)
        sig = pv < 0.05
        ax.text((x1 + x2) / 2.0, yb + h + 0.015, rf"$\mathit{{P}}\!=\!$" + fmt_p_short(pv),
                ha="center", va="bottom", fontsize=6.9,
                color="#111111" if sig else "#666666")


def build_fig_r7():
    with open(f"{MM}/multimodel_ad_summary.json") as f:
        summ = json.load(f)
    ps_df = pd.read_csv(f"{MM}/multimodel_perslice_within_layer_rho.csv")

    # Load 3 representative AD/5xFAD slices across the 3 cohorts
    mtg_mm  = pd.read_csv(f"{MM}/rep_slices/MTG_T4857.csv.gz")
    mtg_vis = pd.read_csv(f"{VIS}/MTG_T4857.csv.gz")
    assert len(mtg_mm) == len(mtg_vis)
    assert np.allclose(mtg_mm["sim_SCimilarity"].values, mtg_vis["sim_healthy_top50"].values, atol=1e-4)
    mtg_mm["imagecol"] = mtg_vis["imagecol"].values
    mtg_mm["imagerow"] = mtg_vis["imagerow"].values

    pfc_mm   = pd.read_csv(f"{MM}/rep_slices/PFC_AD_DS_Nov24_H16.csv.gz")
    mouse_mm = pd.read_csv(f"{MM}/rep_slices/Mouse12m_5X_522.csv.gz")

    rows_spatial = [
        ("MTG AD\n(T4857)",       mtg_mm),
        ("PFC AD-DS\n(Nov24-H16)", pfc_mm),
        ("5xFAD 12 mo\n(522)",    mouse_mm),
    ]
    cols_spatial = [
        ("SCimilarity", "sim_SCimilarity", "RdYlBu_r", C_NAVY),
        ("CellPLM",     "sim_CellPLM",     "RdYlBu_r", C_TEAL),
        ("Geneformer",  "sim_Geneformer",  "RdYlBu_r", C_OCHRE),
        ("scGPT",       "sim_scGPT",       "RdYlBu_r", C_PLUM),
        ("PIG plaque",  "mod_PIG_plaque",  "YlOrRd",   C_BRICK),
    ]

    fig = plt.figure(figsize=(7.50, 7.62), dpi=350, facecolor="white")

    # =========================================================================
    # PANEL a: 3 cohorts x (4 FMs + orthogonal PIG plaque) = 15 spatial maps
    # =========================================================================
    panel_title(fig, 0.012, 0.992, "a",
                "Cross-architecture spatial maps across three AD cohorts (1,035,180-cell Focused AD Atlas)")
    gs_a = gridspec.GridSpec(3, 5, left=0.080, right=0.986, top=0.942, bottom=0.598, wspace=0.07, hspace=0.09)

    ax_c3_pos = None
    ax_c4_pos = None
    for r_i, (rlab, df) in enumerate(rows_spatial):
        x = df["imagecol"].to_numpy()
        y = -df["imagerow"].to_numpy()
        for c_i, (ctit, col, cmap, tcol) in enumerate(cols_spatial):
            ax = fig.add_subplot(gs_a[r_i, c_i])
            vals = df[col].to_numpy()
            lo, hi = np.percentile(vals, [3, 97])
            plot_spatial(ax, x, y, vals, fig, cmap=cmap, vmin=lo, vmax=hi, scale=0.94)
            if r_i == 0:
                ax.set_title(ctit, fontsize=8.3, pad=3.5, color=tcol)
            if c_i == 0:
                pos = ax.get_position()
                fig.text(pos.x0 - 0.012, pos.y0 + pos.height / 2.0, rlab,
                         ha="right", va="center", rotation=90, fontsize=7.6, color="#111111")
            if r_i == 0 and c_i == 3:
                ax_c3_pos = ax.get_position()
            if r_i == 0 and c_i == 4:
                ax_c4_pos = ax.get_position()

    # Subtle vertical divider separating the 4 FM columns from orthogonal PIG plaque
    if ax_c3_pos is not None and ax_c4_pos is not None:
        x_div = (ax_c3_pos.x1 + ax_c4_pos.x0) / 2.0
        fig.add_artist(Line2D([x_div, x_div], [0.596, 0.948],
                              color="#CBD5E1", ls="--", lw=0.85, transform=fig.transFigure))

    add_slim_cbar(fig, [0.220, 0.566, 0.360, 0.0090], "RdYlBu_r",
                  label="Healthy-atlas cosine similarity (3rd–97th pct)", endpoints=("Low", "High"))
    add_slim_cbar(fig, [0.765, 0.566, 0.185, 0.0090], "YlOrRd",
                  label="PIG plaque score", endpoints=("Low", "High"))

    # =========================================================================
    # PANELS b & c: 12-mo 5xFAD vs WT per-slice PIG & DAM coupling across 4 FMs
    # =========================================================================
    leg_bc = [
        Patch(facecolor=C_NAVY_L,  edgecolor=C_NAVY,  lw=0.85, label="12-mo WT (n = 8 slices)"),
        Patch(facecolor=C_BRICK_L, edgecolor=C_BRICK, lw=0.85, label="12-mo 5xFAD (n = 12 slices)"),
    ]
    fig.legend(handles=leg_bc, loc="center", bbox_to_anchor=(0.52, 0.514),
               ncol=2, frameon=False, fontsize=7.9, handlelength=1.2, columnspacing=1.6, handletextpad=0.45)

    panel_title(fig, 0.012, 0.492, "b", "12-mo 5xFAD vs WT PIG coupling (4 FMs)")
    ax_b = fig.add_axes([0.090, 0.326, 0.394, 0.132])
    draw_paired_boxes(ax_b, ps_df, "mod_PIG_plaque", r"Within-layer $\rho$" + "\n(Sim. vs PIG)", seed=11)

    panel_title(fig, 0.506, 0.492, "c", "12-mo 5xFAD vs WT DAM coupling (4 FMs)")
    ax_c = fig.add_axes([0.586, 0.326, 0.394, 0.132])
    draw_paired_boxes(ax_c, ps_df, "mod_DAM_microglia", r"Within-layer $\rho$" + "\n(Sim. vs DAM)", seed=17)

    # =========================================================================
    # PANEL d (Bottom-Left): Longitudinal 4 -> 12 mo 5xFAD GM slice-clustered OLS t-stat
    # =========================================================================
    panel_title(fig, 0.012, 0.264, "d", "5xFAD longitudinal GM shift (80 slices)")
    ax_d = fig.add_axes([0.090, 0.062, 0.295, 0.168])

    ages = ["4mo", "6mo", "8mo", "12mo"]
    x_age = np.array([4, 6, 8, 12])
    ax_d.grid(axis="y", color="#EFEFEF", lw=0.65, zorder=0)
    ax_d.axhline(0.0, color="#94A3B8", ls=":", lw=0.80, zorder=1)
    ax_d.axhline(-1.96, color=C_BRICK, ls="--", lw=0.75, alpha=0.65, zorder=1)
    ax_d.text(3.75, -1.86, r"$\mathit{P}=0.05$", ha="left", va="bottom", fontsize=7.0, color=C_BRICK)

    label_offsets = {
        "SCimilarity": -0.02,
        "CellPLM":     -0.09,
        "Geneformer":  +0.15,
        "scGPT":       +0.00,
    }
    label_suffix = {
        "SCimilarity": "SCimilarity**",
        "CellPLM":     "CellPLM*",
        "Geneformer":  "Geneformer*",
        "scGPT":       "scGPT (ns)",
    }
    for m in MODEL_ORDER:
        ys = [summ[m][f"5xFAD_{a}_GM_ols"]["dx_5X"]["cluster_t"] for a in ages]
        ls = "--" if m == "scGPT" else "-"
        ax_d.plot(x_age, ys, marker=MODEL_MK[m], markersize=4.6, color=MODEL_COLS[m],
                  linestyle=ls, linewidth=1.65, markeredgecolor="white", markeredgewidth=0.45, zorder=3)
        ax_d.text(12.35, ys[-1] + label_offsets[m], label_suffix[m],
                  ha="left", va="center", fontsize=7.4, color=MODEL_COLS[m], clip_on=False)

    ax_d.set_xticks(x_age)
    ax_d.set_xticklabels(["4 mo", "6 mo", "8 mo", "12 mo"], fontsize=7.6)
    ax_d.set_xlim(3.5, 12.2)
    ax_d.set_ylim(-3.35, 0.55)
    ax_d.set_yticks([-3.0, -2.0, -1.0, 0.0])
    ax_d.tick_params(axis="y", labelsize=7.5)
    ax_d.set_ylabel("Slice-clustered OLS t-stat\n(5xFAD vs WT GM)", fontsize=8.1)

    # =========================================================================
    # PANEL e (Bottom-Right): Human PFC 7-CT+depth partial PIG & spot-depth diagnostic
    # =========================================================================
    panel_title(fig, 0.506, 0.264, "e", "Human PFC 7-CT control & spot-depth confounding")
    ax_e1 = fig.add_axes([0.618, 0.062, 0.160, 0.168])
    ax_e2 = fig.add_axes([0.818, 0.062, 0.164, 0.168])

    ys = np.arange(len(MODEL_ORDER))[::-1]
    y_labels = [
        f"{m}\n(GM>WM {summ[m]['human_45_gm_gt_wm']}/45)" for m in MODEL_ORDER
    ]
    bar_cols = [MODEL_COLS[m] for m in MODEL_ORDER]

    # e1: Human PFC AD-DS 7-CT + depth partial PIG rho
    pfc_rhos = [summ[m]["PFC_ADDS_PIG_7ct_depth_partial"]["rho"] for m in MODEL_ORDER]
    ax_e1.grid(axis="x", color="#EFEFEF", lw=0.65, zorder=0)
    ax_e1.axvline(0.0, color="#333333", lw=0.75, zorder=2)
    ax_e1.barh(ys, pfc_rhos, height=0.54, color=bar_cols, edgecolor="none", zorder=3)
    for yv, val in zip(ys, pfc_rhos):
        ha = "right" if val < 0 else "left"
        dx = -0.008 if val < 0 else 0.008
        ax_e1.text(val + dx, yv, f"{val:+.3f}", ha=ha, va="center", fontsize=7.3, color="#111111")
    ax_e1.set_yticks(ys)
    ax_e1.set_yticklabels(y_labels, fontsize=7.3, color="#111111")
    ax_e1.set_xlim(-0.235, 0.115)
    ax_e1.set_xticks([-0.20, -0.10, 0.0, 0.10])
    ax_e1.set_xticklabels(["-0.2", "-0.1", "0", "+0.1"], fontsize=7.2)
    ax_e1.set_xlabel(r"PFC partial $\rho$" + "\n(7-CT + depth)", fontsize=7.8)

    # e2: Spot-depth correlation rho(sim, nGenes) in MTG
    depth_vals = [DEPTH_RHO_MTG[m] for m in MODEL_ORDER]
    ax_e2.grid(axis="x", color="#EFEFEF", lw=0.65, zorder=0)
    ax_e2.axvline(0.0, color="#333333", lw=0.75, zorder=2)
    ax_e2.barh(ys, depth_vals, height=0.54, color=bar_cols, edgecolor="none", alpha=0.88, zorder=3)
    for yv, val in zip(ys, depth_vals):
        ha = "right" if val < 0 else "left"
        dx = -0.06 if val < 0 else 0.06
        ax_e2.text(val + dx, yv, f"{val:+.2f}", ha=ha, va="center", fontsize=7.3, color="#111111")
    ax_e2.set_yticks(ys)
    ax_e2.set_yticklabels([])
    ax_e2.set_xlim(-1.62, 1.32)
    ax_e2.set_xticks([-1.0, 0.0, 1.0])
    ax_e2.set_xticklabels(["-1.0", "0", "+1.0"], fontsize=7.2)
    ax_e2.set_xlabel(r"MTG $\rho$(sim., nGenes)" + "\n(depth coupling)", fontsize=7.8)

    pdf_p = f"{OUT}/FigR7_ad_multimodel_robustness.pdf"
    png_p = f"{OUT}/FigR7_ad_multimodel_robustness.png"
    fig.savefig(pdf_p, dpi=350)
    fig.savefig(png_p, dpi=240)
    plt.close(fig)
    print("Saved Nature-grade Fig R7:", pdf_p)


if __name__ == "__main__":
    build_fig_r7()
