#!/usr/bin/env python3
"""
Generate final Nature-grade Response Figure R8 (Physical Aβ & pTau Immunofluorescence
Orthogonal Validation on Human ITC Visium_SPG_AD) with ALL FOUR foundation models
(SCimilarity, CellPLM, Geneformer, scGPT) and ZERO abbreviated model names:
  - Panel a: Lush 3x5 whole-slice overview (Control, AD Braak V, AD Braak VI)
             showing Anti-Aβ IF, Anti-pTau IF, Stained niches || SCimilarity, CellPLM
  - Panel b: Continuous ±450 um Plaque-Centered Spatial Microenvironment Halo
             aligning all n = 1,115 heavy physical Aβ plaques (>10% area, sigma = 48 um)
             across Anti-Aβ IF, PIG plaque (ref.) || ALL FOUR FMs (SCimilarity, CellPLM,
             Geneformer, scGPT)
  - Panel c: Dose-response across physical Aβ plaque area bins (full model names!)
  - Panel d: Per-slice physical Aβ coupling across 7 AD sections (full model names!)
  - Panel e: Full-width stained microenvironment comparison across ALL FOUR FMs!

Strict True-Print 1x Arial standards (7.50 x 9.35 in @ 350 DPI, pdf.fonttype=42,
bold ONLY lowercase panel letters a-e).
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Patch, Circle
from matplotlib.lines import Line2D
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter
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
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.1,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 7.4,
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

from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = os.environ.get("SCRET_SPG_DIR", str(REPO_ROOT / "results/visium_spg_ad_ihc"))
OUT  = os.environ.get("SCRET_FIGURES_DIR", str(REPO_ROOT / "results/figures"))
os.makedirs(OUT, exist_ok=True)

C_NAVY    = "#1F5A8A"
C_TEAL    = "#2E7D6F"
C_OCHRE   = "#C4732A"
C_BRICK   = "#B83A2D"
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

CMAP_ABETA = LinearSegmentedColormap.from_list(
    "if_abeta",
    ["#DCE4EC", "#FDE68A", "#F59E0B", "#DC2626", "#7F1D1D"],
    N=256,
)
CMAP_PTAU = LinearSegmentedColormap.from_list(
    "if_ptau",
    ["#DCE4EC", "#C7D2FE", "#6366F1", "#4338CA", "#1E1B4B"],
    N=256,
)
NICHE_COLORS = {
    "WM":     "#94A3B8",
    "none":   "#E2E8F0",
    "n_pTau": "#A9CBE8",
    "pTau":   "#4A82BA",
    "n_Ab":   "#F2B872",
    "Ab":     "#D97706",
    "n_both": "#E08A82",
    "both":   "#B83A2D",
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
    ppu = min(w_pt / (xr * 1.07), h_pt / (yr * 1.07))
    diam_pt = nn * ppu * scale
    return max(0.42, min(8.5, (diam_pt ** 2) * 0.77))


def setup_spatial_ax(ax, x, y):
    xr, yr = max(float(np.ptp(x)), 1.0), max(float(np.ptp(y)), 1.0)
    ax.set_xlim(x.min() - xr * 0.04, x.max() + xr * 0.04)
    ax.set_ylim(y.min() - yr * 0.04, y.max() + yr * 0.04)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_continuous_spatial(ax, df, col, fig, cmap, vmin, vmax, scale=0.96, sort_asc=False):
    x = df["pxl_col_in_fullres"].to_numpy()
    y = -df["pxl_row_in_fullres"].to_numpy()
    vals = df[col].to_numpy()
    setup_spatial_ax(ax, x, y)
    s = auto_spot_size(ax, x, y, fig, scale=scale)
    if sort_asc:
        order = np.argsort(vals)
        x, y, vals = x[order], y[order], vals[order]
    ax.scatter(x, y, c=vals, cmap=cmap, vmin=vmin, vmax=vmax,
               s=s, linewidths=0, marker="o", rasterized=True)


def plot_niche_spatial(ax, df, fig, scale=0.96):
    x = df["pxl_col_in_fullres"].to_numpy()
    y = -df["pxl_row_in_fullres"].to_numpy()
    setup_spatial_ax(ax, x, y)
    s = auto_spot_size(ax, x, y, fig, scale=scale)
    cats = np.where(df["is_WM"].to_numpy(), "WM", df["path_groups"].astype(str).to_numpy())
    for cat in ["none", "WM", "n_pTau", "pTau", "n_Ab", "n_both", "Ab", "both"]:
        m = (cats == cat)
        if m.any():
            ax.scatter(x[m], y[m], c=NICHE_COLORS.get(cat, "#E2E8F0"),
                       s=s, linewidths=0, marker="o", rasterized=True)


def add_slim_cbar(fig, rect, cmap, vmin, vmax, label="", ticks=None, ticklabels=None):
    cax = fig.add_axes(rect)
    sm = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor("#444444")
    if ticks is not None:
        cb.set_ticks(ticks)
        if ticklabels is not None:
            cb.set_ticklabels(ticklabels)
        cb.ax.tick_params(labelsize=6.9, length=1.8 if len(ticks) > 2 else 0, width=0.5, pad=1.5, colors="#111111")
    if label:
        cb.ax.set_xlabel(label, fontsize=7.2, labelpad=1.4, color="#111111")
    return cb


def panel_title(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=14.0, fontweight="bold", ha="left", va="top", color="#000000")
    fig.text(x + 0.028, y - 0.0025, title, fontsize=9.2, fontweight="normal", ha="left", va="top", color="#111111")


def p_stars(p):
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "n.s."


def compute_plaque_halo_maps(ad_gm, metrics, thr=0.10, half_um=450.0, bin_um=15.0, sigma_um=48.0):
    rel_dx, rel_dy = [], []
    rel_v = {m: [] for m in metrics}
    n_plaques = 0
    for _, g in ad_gm.groupby("sample_id"):
        xy = np.column_stack([g["pxl_col_in_fullres"].to_numpy(), -g["pxl_row_in_fullres"].to_numpy()])
        dd, _ = cKDTree(xy).query(xy, k=2)
        xy_um = (xy / np.median(dd[:, 1])) * 100.0
        t_um = cKDTree(xy_um)
        p_idx = np.where(g["PAbeta"].to_numpy() > thr)[0]
        n_plaques += len(p_idx)
        vals = {m: g[m].to_numpy() for m in metrics}
        for pi in p_idx:
            nbrs = np.asarray(t_um.query_ball_point(xy_um[pi], r=half_um * 1.45))
            rel_dx.append(xy_um[nbrs, 0] - xy_um[pi, 0])
            rel_dy.append(xy_um[nbrs, 1] - xy_um[pi, 1])
            for m in metrics:
                rel_v[m].append(vals[m][nbrs])

    dx = np.concatenate(rel_dx)
    dy = np.concatenate(rel_dy)
    nbins = int(round((2.0 * half_um) / bin_um)) + 1
    edges = np.linspace(-(half_um + bin_um / 2.0), half_um + bin_um / 2.0, nbins + 1)
    H_cnt, _, _ = np.histogram2d(dy, dx, bins=[edges, edges])
    sig_px = sigma_um / bin_um
    W_sm = gaussian_filter(H_cnt, sigma=sig_px)
    out = {}
    for m in metrics:
        H_sum, _, _ = np.histogram2d(dy, dx, bins=[edges, edges], weights=np.concatenate(rel_v[m]))
        out[m] = gaussian_filter(H_sum, sigma=sig_px) / np.maximum(W_sm, 1e-9)
    return out, n_plaques


def build_fig_r8():
    df = pd.read_csv(f"{BASE}/spg_all4_spots.csv.gz")
    with open(f"{BASE}/spg_all4_summary.json") as f:
        summ = json.load(f)

    ad_gm = df[(df["diagnosis"] == "AD") & (~df["is_WM"])].copy()
    ad_gm["dom_key"] = ad_gm["sample_id"].astype(str) + "_" + ad_gm["BayesSpace_harmony_k07"].astype(str)

    col_map = {
        "SCimilarity": "sim_scimilarity",
        "CellPLM":     "sim_cellplm",
        "Geneformer":  "sim_geneformer",
        "scGPT":       "sim_scgpt",
        "PIG":         "mod_PIG",
    }
    for name, col in col_map.items():
        g = ad_gm.groupby("dom_key")[col]
        ad_gm[f"z_{name}"] = (ad_gm[col] - g.transform("mean")) / (g.transform("std") + 1e-12)

    halo_metrics = ["PAbeta", "z_PIG", "z_SCimilarity", "z_CellPLM", "z_Geneformer", "z_scGPT"]
    halo_maps, n_plaques = compute_plaque_halo_maps(ad_gm, halo_metrics, thr=0.10, half_um=450.0, bin_um=15.0, sigma_um=48.0)

    # Balanced Nature portrait canvas (7.50 x 9.95 in @ 350 DPI): generous height for c, d, e!
    fig = plt.figure(figsize=(7.50, 9.95), dpi=350, facecolor="white")

    # =========================================================================
    # PANEL a (TOP): Lush 3x5 whole-slice overview (Control, AD Braak V, AD Braak VI)
    # =========================================================================
    panel_title(
        fig, 0.012, 0.992, "a",
        r"Whole-slice physical A$\beta$ and pTau immunofluorescence overview (ITC, 10 sections; all 10 in Supp. Fig. S4)"
    )

    rep_slices = [
        ("Control\n(A1-Br3874)",     "V10A27106_A1_Br3874", C_NAVY),
        ("AD Braak V\n(C1-Br3873)",  "V10A27106_C1_Br3873", C_OCHRE),
        ("AD Braak VI\n(D1-Br3880)", "V10T31036_D1_Br3880", C_BRICK),
    ]
    sc_lo, sc_hi = np.percentile(df["sim_scimilarity"].to_numpy(), [3, 97])
    cp_lo, cp_hi = np.percentile(df["sim_cellplm"].to_numpy(), [3, 97])

    gs_a = gridspec.GridSpec(3, 5, left=0.078, right=0.988, top=0.954, bottom=0.692, wspace=0.045, hspace=0.055)
    col_a_titles = [
        (r"Anti-A$\beta$ IF", C_BRICK),
        ("Anti-pTau IF",      "#4338CA"),
        ("Stained niches",    "#222222"),
        ("SCimilarity",       C_NAVY),
        ("CellPLM",           C_TEAL),
    ]
    pos_a = {}
    for r_i, (rlab, sid, rcol) in enumerate(rep_slices):
        sub = df[df["sample_id"] == sid]
        for c_i in range(5):
            ax = fig.add_subplot(gs_a[r_i, c_i])
            if c_i == 0:
                plot_continuous_spatial(ax, sub, "PAbeta", fig, CMAP_ABETA, 0.0, 0.25, scale=0.96, sort_asc=True)
            elif c_i == 1:
                plot_continuous_spatial(ax, sub, "PpTau", fig, CMAP_PTAU, 0.0, 0.05, scale=0.96, sort_asc=True)
            elif c_i == 2:
                plot_niche_spatial(ax, sub, fig, scale=0.96)
            elif c_i == 3:
                plot_continuous_spatial(ax, sub, "sim_scimilarity", fig, "RdYlBu_r", sc_lo, sc_hi, scale=0.96)
            else:
                plot_continuous_spatial(ax, sub, "sim_cellplm", fig, "RdYlBu_r", cp_lo, cp_hi, scale=0.96)
            if r_i == 0:
                ctit, tcol = col_a_titles[c_i]
                ax.set_title(ctit, fontsize=8.0, pad=3.0, color=tcol)
                pos_a[c_i] = ax.get_position()
            if c_i == 0:
                pos = ax.get_position()
                fig.text(pos.x0 - 0.011, pos.y0 + pos.height / 2.0, rlab,
                         ha="right", va="center", rotation=90, fontsize=7.3, color=rcol)

    x_div_a = 0.5 * (pos_a[2].x1 + pos_a[3].x0)
    fig.add_artist(Line2D([x_div_a, x_div_a], [0.690, 0.958], color="#CBD5E1", ls="--", lw=0.85, transform=fig.transFigure))

    y_cba = 0.672
    add_slim_cbar(fig, [pos_a[0].x0 + 0.008, y_cba, pos_a[0].width - 0.016, 0.0064],
                  CMAP_ABETA, 0, 25, label=r"A$\beta$ area (%)", ticks=[0, 12.5, 25], ticklabels=["0", "12", "≥25"])
    add_slim_cbar(fig, [pos_a[1].x0 + 0.008, y_cba, pos_a[1].width - 0.016, 0.0064],
                  CMAP_PTAU, 0, 5, label="pTau area (%)", ticks=[0, 2.5, 5], ticklabels=["0", "2.5", "≥5"])
    niche_leg = [
        Patch(facecolor=NICHE_COLORS["none"], edgecolor="#94A3B8", lw=0.4, label="None"),
        Patch(facecolor=NICHE_COLORS["WM"],   edgecolor="#94A3B8", lw=0.4, label="WM"),
        Patch(facecolor=NICHE_COLORS["pTau"], edgecolor="none", label="pTau"),
        Patch(facecolor=NICHE_COLORS["Ab"],   edgecolor="none", label=r"A$\beta$"),
        Patch(facecolor=NICHE_COLORS["both"], edgecolor="none", label="Both"),
    ]
    cx_a2 = 0.5 * (pos_a[2].x0 + pos_a[2].x1)
    fig.legend(handles=niche_leg, loc="center", bbox_to_anchor=(cx_a2, y_cba - 0.004),
               ncol=3, frameon=False, fontsize=6.5, handlelength=0.8, handleheight=0.8,
               columnspacing=0.55, handletextpad=0.25, labelspacing=0.28)
    x34_0 = pos_a[3].x0 + 0.025
    x34_w = (pos_a[4].x1 - pos_a[3].x0) - 0.050
    add_slim_cbar(fig, [x34_0, y_cba, x34_w, 0.0064], "RdYlBu_r", 0, 1,
                  label="Healthy-atlas similarity (3rd–97th pct)", ticks=[0.04, 0.96], ticklabels=["Low", "High"])

    # =========================================================================
    # PANEL b (BAND 2): Continuous ±450 um Plaque-Centered Halo across ALL 4 FMs (1 x 6)
    # =========================================================================
    panel_title(
        fig, 0.012, 0.628, "b",
        rf"Plaque-centered spatial microenvironment averaging all {n_plaques:,} physical A$\beta$ plaques (>10% area, ±450 µm)"
    )
    gs_b = gridspec.GridSpec(1, 6, left=0.068, right=0.988, top=0.590, bottom=0.484, wspace=0.14)

    halo_specs = [
        (r"Anti-A$\beta$ IF", "PAbeta",        "YlOrRd",   0.01,  0.16, C_BRICK),
        ("PIG (ref.)",        "z_PIG",         "YlOrRd",  -0.04,  0.18, C_OCHRE),
        ("SCimilarity",       "z_SCimilarity", "RdYlBu_r",-0.10,  0.10, C_NAVY),
        ("CellPLM",           "z_CellPLM",     "RdYlBu_r",-0.10,  0.10, C_TEAL),
        ("Geneformer",        "z_Geneformer",  "RdYlBu_r",-0.10,  0.10, C_OCHRE),
        ("scGPT",             "z_scGPT",       "RdYlBu_r",-0.10,  0.10, C_PLUM),
    ]
    pos_b = {}
    for c_i, (tit, mkey, cmap, lo, hi, tcol) in enumerate(halo_specs):
        ax = fig.add_subplot(gs_b[0, c_i])
        ax.imshow(halo_maps[mkey], origin="lower", extent=[-450, 450, -450, 450],
                  cmap=cmap, vmin=lo, vmax=hi, interpolation="bicubic")
        for r_um in [100, 250]:
            ax.add_patch(Circle((0, 0), r_um, fill=False, edgecolor="#1E293B", ls="--", lw=0.55, alpha=0.58))
        if c_i == 0:
            ax.text(0, 268, "250 µm", ha="center", va="bottom", fontsize=5.7, color="#1E293B")
            ax.text(0, 110, "100 µm", ha="center", va="bottom", fontsize=5.5, color="#1E293B")
        ax.set_title(tit, fontsize=7.9, pad=3.0, color=tcol)
        ax.set_xticks([-400, 0, 400])
        ax.set_yticks([-400, 0, 400])
        ax.tick_params(labelsize=6.4, length=2.0, pad=1.4)
        ax.set_xlabel(r"$\Delta x$ (µm)", fontsize=6.9, labelpad=1.2)
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.55)
            ax.spines[sp].set_color("#64748B")
        if c_i == 0:
            ax.set_ylabel(r"$\Delta y$ (µm)", fontsize=6.9, labelpad=1.2)
        else:
            ax.set_yticklabels([])
        pos_b[c_i] = ax.get_position()

    x_div_b = 0.5 * (pos_b[1].x1 + pos_b[2].x0)
    fig.add_artist(Line2D([x_div_b, x_div_b], [0.482, 0.594], color="#CBD5E1", ls="--", lw=0.85, transform=fig.transFigure))

    y_cbb = 0.444
    add_slim_cbar(fig, [pos_b[0].x0 + 0.02, y_cbb, (pos_b[1].x1 - pos_b[0].x0) - 0.04, 0.0064],
                  "YlOrRd", 0, 1, label=r"Physical A$\beta$ / PIG enrichment", ticks=[0.04, 0.96], ticklabels=["Baseline", "High"])
    add_slim_cbar(fig, [pos_b[2].x0 + 0.12, y_cbb, (pos_b[5].x1 - pos_b[2].x0) - 0.24, 0.0064],
                  "RdYlBu_r", -0.10, 0.10, label="Within-layer healthy similarity (z-score)", ticks=[-0.10, 0.0, 0.10], ticklabels=["−0.10", "0", "+0.10"])

    # =========================================================================
    # BAND 3 (PANELS c & d): Generous tall 2-column row — ZERO squashing!
    # =========================================================================
    y_cd_head = 0.398
    y_cd_bot  = 0.228
    h_cd      = 0.144

    # --- PANEL c (Band 3 Left): Dose-response by physical Aβ plaque area ---
    panel_title(fig, 0.012, y_cd_head, "c", r"Dose-response by physical A$\beta$ plaque area (AD GM)")
    ax_c = fig.add_axes([0.088, y_cd_bot, 0.295, h_cd])

    ad_gm["ab_bin"] = pd.cut(ad_gm["PAbeta"], bins=[-1, 0, 0.05, 0.15, 1.0], labels=["0%", "0–5%", "5–15%", ">15%"])
    bins_order = ["0%", "0–5%", "5–15%", ">15%"]
    x_bins = np.arange(len(bins_order))

    ax_c.grid(axis="y", color="#EFEFEF", lw=0.65, zorder=0)
    ax_c.axhline(0.0, color="#94A3B8", ls=":", lw=0.75, zorder=1)

    pig_m = [-ad_gm.loc[ad_gm["ab_bin"] == b, "z_PIG"].mean() for b in bins_order]
    pig_e = [ad_gm.loc[ad_gm["ab_bin"] == b, "z_PIG"].sem() for b in bins_order]
    ax_c.errorbar(x_bins, pig_m, yerr=pig_e, color=C_SLATE, ls="--", lw=1.20,
                  marker="o", markersize=2.8, capsize=1.8, elinewidth=0.70, alpha=0.80, zorder=2)
    ax_c.text(3.16, pig_m[-1], "−PIG (ref.)", ha="left", va="center", fontsize=7.0, color=C_SLATE, clip_on=False)

    end_off = {"scGPT": +0.012, "Geneformer": +0.008, "SCimilarity": +0.020, "CellPLM": -0.028}
    end_lab = {
        "SCimilarity": "SCimilarity***",
        "CellPLM":     "CellPLM***",
        "Geneformer":  "Geneformer**",
        "scGPT":       "scGPT (n.s.)",
    }
    for m in MODEL_ORDER:
        ys = [ad_gm.loc[ad_gm["ab_bin"] == b, f"z_{m}"].mean() for b in bins_order]
        es = [ad_gm.loc[ad_gm["ab_bin"] == b, f"z_{m}"].sem() for b in bins_order]
        ls = "--" if m == "scGPT" else "-"
        ax_c.errorbar(x_bins, ys, yerr=es, color=MODEL_COLS[m], ls=ls, lw=1.50,
                      marker=MODEL_MK[m], markersize=4.0, markeredgecolor="white", markeredgewidth=0.35,
                      capsize=2.0, elinewidth=0.75, zorder=4 if m in ("SCimilarity", "CellPLM") else 3)
        ax_c.text(3.16, ys[-1] + end_off[m], end_lab[m], ha="left", va="center", fontsize=7.0, color=MODEL_COLS[m], clip_on=False)

    ax_c.set_xticks(x_bins)
    ax_c.set_xticklabels(["0%", "0–5%", "5–15%", ">15%"], fontsize=7.3)
    ax_c.set_xlim(-0.25, 3.12)
    ax_c.set_ylim(-0.42, 0.11)
    ax_c.set_yticks([-0.4, -0.2, 0.0])
    ax_c.set_ylabel("Healthy-atlas similarity\n(within-layer z-score)", fontsize=7.5)
    ax_c.set_xlabel(r"Spot A$\beta$ IF area fraction", fontsize=7.5, labelpad=2.0)

    # --- PANEL d (Band 3 Right): Per-slice physical Aβ check across 7 AD slices ---
    panel_title(fig, 0.506, y_cd_head, "d", r"Per-slice physical A$\beta$ check (7 AD slices)")
    ax_d = fig.add_axes([0.594, y_cd_bot, 0.392, h_cd])

    ax_d.grid(axis="y", color="#EFEFEF", lw=0.65, zorder=0)
    ax_d.axhline(0.0, color="#64748B", ls="--", lw=0.72, zorder=1)
    pig_med = -summ["canonical_PIG_benchmark"]["perslice_PAbeta_med"]
    ax_d.axhline(pig_med, color=C_SLATE, ls=":", lw=0.90, zorder=1)
    ax_d.text(-0.48, -0.075, f"−PIG ({pig_med:+.3f})", ha="left", va="top", fontsize=6.6, color=C_SLATE)

    rng = np.random.default_rng(42)
    m_keys = [("SCimilarity", "scimilarity"), ("CellPLM", "cellplm"), ("Geneformer", "geneformer"), ("scGPT", "scgpt")]
    xs_m = np.arange(len(m_keys))
    for i, (m_disp, m_key) in enumerate(m_keys):
        col = MODEL_COLS[m_disp]
        dom_r = np.array(summ[m_key]["perslice_PAbeta_dom"]["rhos"])
        dad_r = np.array(summ[m_key]["perslice_PAbeta_dadj"]["rhos"])
        p_dom = summ[m_key]["perslice_PAbeta_dom"]["wilcoxon_p_less"]
        p_dad = summ[m_key]["perslice_PAbeta_dadj"]["wilcoxon_p_less"]
        n_dom = summ[m_key]["perslice_PAbeta_dom"]["neg_of_7"]
        n_dad = summ[m_key]["perslice_PAbeta_dadj"]["neg_of_7"]
        x_l, x_r = i - 0.17, i + 0.17
        jit = rng.uniform(-0.04, 0.04, size=len(dom_r))

        ax_d.scatter(np.full(len(dom_r), x_l) + jit, dom_r, s=14, color=col, edgecolor="white", lw=0.35, alpha=0.90, zorder=4)
        ax_d.plot([x_l - 0.11, x_l + 0.11], [np.median(dom_r)] * 2, color="#111111", lw=1.35, zorder=5)
        ax_d.scatter(np.full(len(dad_r), x_r) + jit, dad_r, s=14, facecolors="white", edgecolors=col, lw=0.90, alpha=0.95, zorder=4)
        ax_d.plot([x_r - 0.11, x_r + 0.11], [np.median(dad_r)] * 2, color=col, lw=1.35, zorder=5)

        s_dom = f"{n_dom}/7{p_stars(p_dom) if p_dom < 0.05 else ''}"
        s_dad = f"{n_dad}/7{p_stars(p_dad) if p_dad < 0.05 else ''}"
        ax_d.text(x_l, 0.068, s_dom, ha="center", va="bottom", fontsize=6.5, color="#111111" if p_dom < 0.05 else "#666666")
        ax_d.text(x_r, 0.049, s_dad, ha="center", va="bottom", fontsize=6.5, color=col if p_dad < 0.05 else "#666666")

    leg_d = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#333333", markeredgecolor="white", markersize=4.2, label="Within-layer"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#333333", markeredgewidth=0.9, markersize=4.2, label="+ Depth-controlled"),
    ]
    ax_d.legend(handles=leg_d, loc="lower right", bbox_to_anchor=(1.01, -0.02), ncol=2,
                frameon=False, fontsize=6.4, handletextpad=0.18, columnspacing=0.50, borderaxespad=0.15)
    ax_d.set_xticks(xs_m)
    ax_d.set_xticklabels(MODEL_ORDER, fontsize=7.4)
    ax_d.set_xlim(-0.55, 3.55)
    ax_d.set_ylim(-0.100, 0.088)
    ax_d.set_yticks([-0.08, -0.04, 0.00, 0.04])
    ax_d.set_ylabel(r"Similarity vs A$\beta$ area" + "\n" + r"(Spearman $\rho$ per slice)", fontsize=7.4)

    # =========================================================================
    # BAND 4 (PANEL e): FULL-WIDTH Tall Stained Microenvironments (-PIG ref. + all 4 FMs)
    # =========================================================================
    panel_title(fig, 0.012, 0.178, "e", r"Healthy similarity across stained microenvironments (−PIG reference + all 4 FMs)")
    ax_e = fig.add_axes([0.096, 0.032, 0.890, 0.106])

    pg_order  = ["none", "pTau", "n_Ab", "Ab", "both"]
    pg_labels = ["None (4,548)", "pTau (8,893)", r"Near A$\beta$ (2,459)", r"A$\beta$ (1,124)", r"A$\beta$+pTau (734)"]
    x_pg = np.arange(len(pg_order))
    e_series = [
        ("−PIG (ref.)",  "z_PIG",         -1.0, "#94A3B8"),
        ("SCimilarity",  "z_SCimilarity", +1.0, C_NAVY),
        ("CellPLM",      "z_CellPLM",     +1.0, C_TEAL),
        ("Geneformer",   "z_Geneformer",  +1.0, C_OCHRE),
        ("scGPT",        "z_scGPT",       +1.0, C_PLUM),
    ]
    w_bar = 0.155
    offsets = np.linspace(-2.0 * w_bar, 2.0 * w_bar, len(e_series))

    ax_e.grid(axis="y", color="#EFEFEF", lw=0.65, zorder=0)
    ax_e.axhline(0.0, color="#64748B", lw=0.72, zorder=2)

    for s_i, (s_lab, s_col, s_sign, col) in enumerate(e_series):
        ref_v = s_sign * ad_gm.loc[ad_gm["path_groups"] == "none", s_col].to_numpy()
        means, sems, pvs = [], [], []
        for pg in pg_order:
            v = s_sign * ad_gm.loc[ad_gm["path_groups"] == pg, s_col].to_numpy()
            means.append(v.mean())
            sems.append(v.std(ddof=1) / np.sqrt(len(v)))
            pvs.append(1.0 if pg == "none" else mannwhitneyu(v, ref_v, alternative="two-sided").pvalue)

        xs = x_pg + offsets[s_i]
        ax_e.bar(xs, means, width=w_bar * 0.90, color=col, edgecolor="none", label=s_lab, zorder=3)
        ax_e.errorbar(xs, means, yerr=sems, fmt="none", ecolor="#111111", elinewidth=0.62, capsize=1.4, zorder=4)
        for idx in range(1, len(pg_order)):
            if pvs[idx] < 0.05 and means[idx] < 0:
                ax_e.text(xs[idx], means[idx] - sems[idx] - 0.012, p_stars(pvs[idx]),
                          ha="center", va="top", fontsize=6.4, color=col if s_i > 0 else "#475569")

    ax_e.legend(loc="lower center", bbox_to_anchor=(0.50, 1.03), ncol=5, frameon=False,
                fontsize=7.3, handlelength=1.0, columnspacing=1.25, handletextpad=0.32, borderaxespad=0.0)
    ax_e.set_xticks(x_pg)
    ax_e.set_xticklabels(pg_labels, fontsize=7.4)
    ax_e.set_xlim(-0.52, 4.52)
    ax_e.set_ylim(-0.46, 0.13)
    ax_e.set_yticks([-0.4, -0.2, 0.0, 0.1])
    ax_e.set_ylabel("Healthy-atlas similarity\n(within-layer z-score)", fontsize=7.2)

    pdf_p = f"{OUT}/FigR8_ad_physical_if.pdf"
    png_p = f"{OUT}/FigR8_ad_physical_if.png"
    fig.savefig(pdf_p, dpi=350)
    fig.savefig(png_p, dpi=240)
    plt.close(fig)
    print("Saved Final 4-Model Full-Name Fig R8:", pdf_p)


if __name__ == "__main__":
    build_fig_r8()
