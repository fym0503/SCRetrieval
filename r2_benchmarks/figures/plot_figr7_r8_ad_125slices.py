#!/usr/bin/env python3
"""
Generate redesigned Nature-grade Response Figures R5 (Dataset Expansion & Healthy Baselines)
and R6 (Label-First Orthogonal Pathology Validation), strictly aligned with Manuscript Fig. 6
and Round 1 visual storytelling principles:
  - Visual-first, Label-first: show ground-truth anatomical layers & PIG/DAM labels BEFORE model output
  - Harmonious 6-column density across Fig R5 a-c (6 MTG + 12 PFC + 12 Mouse = 30 slices, zero empty gaps!)
  - Crystal-clear 2-line GM vs WM longitudinal trajectory in Fig R5e (1-second takeaway!)
  - Massively decluttered Fig R6 b-c (clean 2-line mouse trajectories + single 5-row human summary bar)
  - Strict True-Print 1x Arial (7.50 x 8.28 in @ 350 DPI, pdf.fonttype=42, bold ONLY panel letters)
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
import statsmodels.formula.api as smf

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
    "legend.fontsize": 7.7,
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

from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[2]
BASE = os.environ.get("SCRET_AD_RESULTS_DIR", str(REPO_ROOT / "results/ad_public_validation"))
VIS  = os.environ.get("SCRET_AD_VIS_DIR", f"{BASE}/vis_slices")
OUT  = os.environ.get("SCRET_FIGURES_DIR", str(REPO_ROOT / "results/figures"))
os.makedirs(OUT, exist_ok=True)

# Muted Nature palette
C_NAVY    = "#1F5A8A"
C_NAVY_L  = "#BFD6E8"
C_BRICK   = "#B83A2D"
C_BRICK_L = "#E8B7B2"
C_OCHRE   = "#C4732A"
C_ROSE    = "#C97A73"
C_TEAL    = "#2E7D6F"
C_PURPLE  = "#6D28D9"
C_SLATE   = "#64748B"

# Clean categorical palettes for published ground-truth anatomical labels
HUMAN_LAYER_COLS = {
    "L1–L2": "#8FB8DE",
    "L3–L4": "#3B7A9E",
    "L5–L6": "#D98A4E",
    "WM":    "#64748B",
}
MOUSE_REG_COLS = {
    "Cortex":      "#3B7A9E",
    "Hippocampus": "#2E7D6F",
    "Thalamus":    "#D98A4E",
    "Other GM":    "#CBD5E1",
    "WM":          "#64748B",
}


def auto_spot_size(ax, x, y, fig, scale=0.96):
    fig.canvas.draw()
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    w_pt, h_pt = bbox.width * 72.0, bbox.height * 72.0
    xr = max(float(np.ptp(x)), 1.0)
    yr = max(float(np.ptp(y)), 1.0)
    pts = np.column_stack([x, y])
    step = max(1, len(pts) // 200)
    sub = pts[::step]
    dmat = np.sqrt(((sub[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
    dmat[dmat == 0] = np.inf
    nn = float(np.median(np.min(dmat, axis=1)))
    ppu = min(w_pt / (xr * 1.07), h_pt / (yr * 1.07))
    diam_pt = nn * ppu * scale
    return max(0.45, min(11.0, (diam_pt ** 2) * 0.77))


def plot_spatial(ax, df, col, fig, cmap="RdYlBu_r", vmin=None, vmax=None, scale=0.96):
    x = df["imagecol"].to_numpy()
    y = -df["imagerow"].to_numpy()
    xr, yr = max(float(np.ptp(x)), 1.0), max(float(np.ptp(y)), 1.0)
    ax.set_xlim(x.min() - xr * 0.04, x.max() + xr * 0.04)
    ax.set_ylim(y.min() - yr * 0.04, y.max() + yr * 0.04)
    ax.set_aspect("equal")
    ax.axis("off")
    s = auto_spot_size(ax, x, y, fig, scale=scale)
    ax.scatter(x, y, c=df[col].to_numpy(), cmap=cmap, vmin=vmin, vmax=vmax,
               s=s, linewidths=0, marker="o", rasterized=True)


def plot_categorical_anatomy(ax, df, cat_vals, palette, order, fig, scale=0.96):
    x = df["imagecol"].to_numpy()
    y = -df["imagerow"].to_numpy()
    xr, yr = max(float(np.ptp(x)), 1.0), max(float(np.ptp(y)), 1.0)
    ax.set_xlim(x.min() - xr * 0.04, x.max() + xr * 0.04)
    ax.set_ylim(y.min() - yr * 0.04, y.max() + yr * 0.04)
    ax.set_aspect("equal")
    ax.axis("off")
    s = auto_spot_size(ax, x, y, fig, scale=scale)
    arr = np.asarray(cat_vals)
    for k in order:
        m = (arr == k)
        if m.any():
            ax.scatter(x[m], y[m], c=palette[k], s=s, linewidths=0, marker="o", rasterized=True)


def add_slim_cbar(fig, rect, cmap, vmin, vmax, label="", fmt="{:.2f}", endpoints=None):
    cax = fig.add_axes(rect)
    sm = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor("#444444")
    if endpoints is not None:
        cb.set_ticks([vmin + 0.04 * (vmax - vmin), vmax - 0.04 * (vmax - vmin)])
        cb.set_ticklabels(endpoints)
        cb.ax.tick_params(labelsize=7.5, length=0, pad=1.8, colors="#111111")
    else:
        cb.set_ticks([vmin, (vmin + vmax) / 2.0, vmax])
        cb.set_ticklabels([fmt.format(vmin), fmt.format((vmin + vmax) / 2.0), fmt.format(vmax)])
        cb.ax.tick_params(labelsize=7.4, length=2.2, width=0.55, pad=1.8, colors="#111111")
    if label:
        cb.ax.set_xlabel(label, fontsize=7.8, labelpad=1.8, color="#111111")
    return cb


def panel_title(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=14.0, fontweight="bold", ha="left", va="top", color="#000000")
    fig.text(x + 0.028, y - 0.003, title, fontsize=9.4, fontweight="normal", ha="left", va="top", color="#111111")


def p_stars(p):
    if p < 1e-3:
        return "***"
    if p < 1e-2:
        return "**"
    if p < 5e-2:
        return "*"
    return "n.s."


def map_mtg_layer(val):
    s = str(val)
    if "White" in s:
        return "WM"
    if s in ("Layer 1", "Layer 2"):
        return "L1–L2"
    if s in ("Layer 3", "Layer 4"):
        return "L3–L4"
    return "L5–L6"


def map_pfc_layer(val):
    s = str(val)
    if "WM" in s:
        return "WM"
    if s in ("L1", "L2/3"):
        return "L1–L2"
    if s in ("L3/4", "L3/4/5"):
        return "L3–L4"
    return "L5–L6"


def map_mouse_region(val):
    s = str(val).lower()
    if "wm" in s:
        return "WM"
    if "ctx" in s:
        return "Cortex"
    if "hippocampus" in s:
        return "Hippocampus"
    if "thalamus" in s:
        return "Thalamus"
    return "Other GM"


# =============================================================================
# FIGURE R5 (Compiled Response Figure 6):
# Multi-cohort spatial expansion (6 MTG + 12 PFC + 12 Mouse = 30 slices)
# + Clean 55-slice GM>WM baseline + Crystal-clear 2-line GM vs WM 5xFAD shift
# =============================================================================
def build_fig_r5():
    mtg_ctrl = ["1-1", "2-5", "18-64"]
    mtg_ad   = ["2-3", "2-8", "T4857"]
    mtg_dfs  = {sid: pd.read_csv(f"{VIS}/MTG_{sid}.csv.gz") for sid in mtg_ctrl + mtg_ad}

    # Load full PFC and Mouse tables so we can select 12 clean near-square slices per cohort!
    ts1 = pd.read_csv(f"{BASE}/miyoshi_table_s1.csv")
    dx_map = dict(zip(ts1["Seq.ID"].astype(str).str.strip(), ts1["Diagnosis"].astype(str).str.strip()))

    pfc_all = pd.read_csv(
        f"{BASE}/GSE233208_human_pfc_spot_results.csv.gz",
        usecols=["Sample", "imagerow", "imagecol", "sim_healthy_top50"],
    )
    pfc_all["Dx"] = pfc_all["Sample"].map(dx_map)

    # 12 Human PFC slices (2 rows x 6 cols): Row 0 = 3 Control | 3 earlyAD; Row 1 = 3 AD | 3 AD-DS
    pfc_top = [
        ("Ctrl (Nov24-H9)",     "Nov_24_2021_VisiumHuman_9", C_NAVY),
        ("Ctrl (Nov24-H5)",     "Nov_24_2021_VisiumHuman_5", C_NAVY),
        ("Ctrl (Dec13-H5)",     "Dec_13_2021_Human5",        C_NAVY),
        ("earlyAD (Nov24-H2)",  "Nov_24_2021_VisiumHuman_2", C_OCHRE),
        ("earlyAD (Dec13-H6)",  "Dec_13_2021_Human6",        C_OCHRE),
        ("earlyAD (Nov24-H6)",  "Nov_24_2021_VisiumHuman_6", C_OCHRE),
    ]
    pfc_bot = [
        ("AD (Dec20-H7)",       "Dec_20_2021_Human7",         C_ROSE),
        ("AD (Nov24-H15)",      "Nov_24_2021_VisiumHuman_15", C_ROSE),
        ("AD (Dec13-H7)",       "Dec_13_2021_Human7",         C_ROSE),
        ("AD-DS (Dec20-H8)",    "Dec_20_2021_Human8",         C_BRICK),
        ("AD-DS (Dec13-H8)",    "Dec_13_2021_Human8",         C_BRICK),
        ("AD-DS (Nov24-H16)",   "Nov_24_2021_VisiumHuman_16", C_BRICK),
    ]

    m5x_all = pd.read_csv(
        f"{BASE}/GSE233208_5xfad_spot_results.csv.gz",
        usecols=["SAMPLE", "Age", "Condition", "annotation", "nCount_Spatial", "nFeature_Spatial",
                 "imagerow", "imagecol", "sim_healthy_top50"],
    )
    m12 = m5x_all[m5x_all["Age"] == "12mo"]
    # 12 Mouse 12-mo slices (2 rows x 6 cols): Row 0 = 6 WT; Row 1 = 6 5xFAD
    mouse_wt_ids = [513, 321, 211, 711, 311, 524]
    mouse_5x_ids = [522, 314, 411, 621, 622, 712]

    # Exact GM vs WM slice-clustered OLS across 4, 6, 8, 12 mo for Panel e
    m5x_all["is_WM"]   = m5x_all["annotation"].astype(str).str.contains("WM", case=False, na=False)
    m5x_all["dx_5X"]   = (m5x_all["Condition"] == "5X").astype(int)
    m5x_all["log_umi"] = np.log1p(m5x_all["nCount_Spatial"])
    m5x_all["log_gene"]= np.log1p(m5x_all["nFeature_Spatial"])
    ages = ["4mo", "6mo", "8mo", "12mo"]
    ols_gm, ols_wm = [], []
    for age in ages:
        for is_wm, store in [(False, ols_gm), (True, ols_wm)]:
            sub = m5x_all[(m5x_all["Age"] == age) & (m5x_all["is_WM"] == is_wm)].dropna(
                subset=["annotation", "sim_healthy_top50"]
            )
            mod = smf.ols("sim_healthy_top50 ~ dx_5X + C(annotation) + log_umi + log_gene", data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": sub["SAMPLE"]}
            )
            store.append((float(mod.params["dx_5X"]), float(mod.bse["dx_5X"]), float(mod.pvalues["dx_5X"])))

    mtg_gmwm = pd.read_csv(f"{BASE}/GSE220442_slice_gm_wm.csv")
    pfc_sum  = pd.read_csv(f"{BASE}/GSE233208_human_pfc_slice_summary.csv")
    pfc_sum["Diagnosis"] = pfc_sum["Sample"].map(dx_map)
    spg_itc  = pd.read_csv(
        f"{BASE}/visium_spg_ad_ihc/spg_all4_spots.csv.gz",
        usecols=["sample_id", "diagnosis", "is_WM", "sim_scimilarity"],
    )

    fig = plt.figure(figsize=(7.50, 8.28), dpi=350, facecolor="white")

    # --- PANEL a: All 6 Human MTG sections (1 x 6) ---
    panel_title(fig, 0.012, 0.990, "a", "Human MTG (GSE220442; all 6 sections, 25,293 spots)")
    gs_a = gridspec.GridSpec(1, 6, left=0.018, right=0.986, top=0.946, bottom=0.834, wspace=0.05)
    mtg_vals = np.concatenate([df["sim_healthy_top50"].to_numpy() for df in mtg_dfs.values()])
    mtg_lo, mtg_hi = np.percentile(mtg_vals, [3, 97])

    mtg_ordered = [("Ctrl " + s, s, C_NAVY) for s in mtg_ctrl] + [("AD " + s, s, C_BRICK) for s in mtg_ad]
    for i, (lab, sid, col) in enumerate(mtg_ordered):
        ax = fig.add_subplot(gs_a[0, i])
        plot_spatial(ax, mtg_dfs[sid], "sim_healthy_top50", fig, vmin=mtg_lo, vmax=mtg_hi, scale=0.95)
        ax.set_title(lab, fontsize=7.8, pad=2.2, color=col)
    fig.add_artist(Line2D([0.502, 0.502], [0.834, 0.950], color="#CBD5E1", ls="--", lw=0.80, transform=fig.transFigure))
    add_slim_cbar(fig, [0.340, 0.809, 0.320, 0.0080], "RdYlBu_r", mtg_lo, mtg_hi,
                  label="Healthy-atlas cosine similarity (Top-50)")

    # --- PANEL b: 12 Human PFC sections (2 x 6 — dense, balanced, zero gaps!) ---
    panel_title(fig, 0.012, 0.762, "b", "Human PFC clinical staging (GSE233208; 12 of 39 sections; full 39 in Supp. Fig. S1)")
    gs_b = gridspec.GridSpec(2, 6, left=0.018, right=0.986, top=0.720, bottom=0.530, wspace=0.05, hspace=0.22)
    pfc_lo, pfc_hi = np.percentile(pfc_all["sim_healthy_top50"].to_numpy(), [3, 97])

    for r_i, row_spec in enumerate([pfc_top, pfc_bot]):
        for c_i, (lab, smp, col) in enumerate(row_spec):
            ax = fig.add_subplot(gs_b[r_i, c_i])
            sub = pfc_all[pfc_all["Sample"] == smp]
            plot_spatial(ax, sub, "sim_healthy_top50", fig, vmin=pfc_lo, vmax=pfc_hi, scale=0.95)
            ax.set_title(lab, fontsize=7.1, pad=1.8, color=col)
    fig.add_artist(Line2D([0.502, 0.502], [0.530, 0.724], color="#CBD5E1", ls="--", lw=0.80, transform=fig.transFigure))
    add_slim_cbar(fig, [0.340, 0.504, 0.320, 0.0080], "RdYlBu_r", pfc_lo, pfc_hi,
                  label="Healthy-atlas cosine similarity (Top-50)")

    # --- PANEL c: 12 Mouse 12-mo coronal sections (2 x 6: 6 WT vs 6 5xFAD) ---
    panel_title(fig, 0.012, 0.458, "c", "Mouse 12-month coronal sections (GSE233208; 12 of 80; full 80 in Supp. Figs. S2–S3)")
    gs_c = gridspec.GridSpec(2, 6, left=0.018, right=0.986, top=0.418, bottom=0.252, wspace=0.05, hspace=0.20)
    m_lo, m_hi = np.percentile(m12["sim_healthy_top50"].to_numpy(), [3, 97])

    for c_i, sid in enumerate(mouse_wt_ids):
        ax = fig.add_subplot(gs_c[0, c_i])
        plot_spatial(ax, m12[m12["SAMPLE"] == sid], "sim_healthy_top50", fig, vmin=m_lo, vmax=m_hi, scale=0.95)
        ax.set_title(f"WT {sid}", fontsize=7.4, pad=1.6, color=C_NAVY)
    for c_i, sid in enumerate(mouse_5x_ids):
        ax = fig.add_subplot(gs_c[1, c_i])
        plot_spatial(ax, m12[m12["SAMPLE"] == sid], "sim_healthy_top50", fig, vmin=m_lo, vmax=m_hi, scale=0.95)
        ax.set_title(f"5xFAD {sid}", fontsize=7.4, pad=1.6, color=C_BRICK)
    add_slim_cbar(fig, [0.340, 0.226, 0.320, 0.0080], "RdYlBu_r", m_lo, m_hi,
                  label="Healthy-atlas cosine similarity (Top-50)")

    # --- PANEL d (Bottom-Left): Paired GM vs WM baseline across all 55 human sections ---
    panel_title(fig, 0.012, 0.182, "d", "GM vs WM baseline (all 55 human slices)")
    ax_d = fig.add_axes([0.088, 0.044, 0.402, 0.112])

    mtg_piv = mtg_gmwm.pivot(index=["slice_id", "category"], columns="compartment", values="sim_healthy_top50").reset_index()
    pfc_piv = pfc_sum.pivot(index=["Sample", "Diagnosis"], columns="is_WM", values="sim_healthy").reset_index()
    itc_piv = spg_itc.groupby(["sample_id", "diagnosis", "is_WM"])["sim_scimilarity"].mean().unstack("is_WM").reset_index()

    for _, row in mtg_piv.iterrows():
        is_c = (row["category"] == "control")
        x0, x1 = (0.0, 0.62) if is_c else (1.12, 1.74)
        col = C_NAVY if is_c else C_BRICK
        ax_d.plot([x0, x1], [row["GM"], row["WM"]], color=col, lw=1.05, alpha=0.68, zorder=2)
        ax_d.scatter([x0, x1], [row["GM"], row["WM"]], s=18, color=col, edgecolor="white", lw=0.4, zorder=3)

    for _, row in pfc_piv.iterrows():
        is_c = (row["Diagnosis"] == "Control")
        x0, x1 = (2.48, 3.10) if is_c else (3.60, 4.22)
        col = C_NAVY if is_c else C_BRICK
        ax_d.plot([x0, x1], [row[False], row[True]], color=col, lw=0.68, alpha=0.35, zorder=2)
        ax_d.scatter([x0, x1], [row[False], row[True]], s=11, color=col, edgecolor="white", lw=0.3, alpha=0.80, zorder=3)

    for _, row in itc_piv.iterrows():
        is_c = (row["diagnosis"] == "Control")
        x0, x1 = (4.96, 5.58) if is_c else (6.08, 6.70)
        col = C_NAVY if is_c else C_BRICK
        ax_d.plot([x0, x1], [row[False], row[True]], color=col, lw=0.95, alpha=0.62, zorder=2)
        ax_d.scatter([x0, x1], [row[False], row[True]], s=16, color=col, edgecolor="white", lw=0.35, zorder=3)

    ax_d.axvline(2.11, color="#CBD5E1", ls=":", lw=0.85)
    ax_d.axvline(4.59, color="#CBD5E1", ls=":", lw=0.85)
    ax_d.grid(axis="y", color="#EFEFEF", lw=0.65, zorder=0)
    ax_d.set_xticks([0.0, 0.62, 1.12, 1.74, 2.48, 3.10, 3.60, 4.22, 4.96, 5.58, 6.08, 6.70])
    ax_d.set_xticklabels(["GM", "WM"] * 6, fontsize=6.6)
    ax_d.set_xlim(-0.32, 7.02)
    ax_d.set_ylim(0.842, 0.982)
    ax_d.set_yticks([0.86, 0.90, 0.94])
    ax_d.tick_params(axis="y", labelsize=7.5)
    ax_d.set_ylabel("Mean similarity", fontsize=8.1)
    ax_d.text(0.31, 0.845, "Ctrl", ha="center", va="bottom", fontsize=6.8, color=C_NAVY)
    ax_d.text(1.43, 0.845, "AD",   ha="center", va="bottom", fontsize=6.8, color=C_BRICK)
    ax_d.text(2.79, 0.845, "Ctrl", ha="center", va="bottom", fontsize=6.8, color=C_NAVY)
    ax_d.text(3.91, 0.845, "AD*",  ha="center", va="bottom", fontsize=6.8, color=C_BRICK)
    ax_d.text(5.27, 0.845, "Ctrl", ha="center", va="bottom", fontsize=6.8, color=C_NAVY)
    ax_d.text(6.39, 0.845, "AD",   ha="center", va="bottom", fontsize=6.8, color=C_BRICK)
    ax_d.text(0.87, 0.978, "MTG: 6/6",   ha="center", va="top", fontsize=7.1, color="#222222")
    ax_d.text(3.35, 0.978, "PFC: 39/39", ha="center", va="top", fontsize=7.1, color="#222222")
    ax_d.text(5.83, 0.978, "ITC: 10/10", ha="center", va="top", fontsize=7.1, color="#222222")

    # --- PANEL e (Bottom-Right): CRYSTAL-CLEAR 2-line GM vs WM 5xFAD longitudinal shift ---
    panel_title(fig, 0.518, 0.182, "e", "5xFAD vs WT shift over age (all 80 slices)")
    ax_e = fig.add_axes([0.602, 0.044, 0.378, 0.112])

    x_age = np.array([4, 6, 8, 12])
    gm_b  = np.array([v[0] * 1000.0 for v in ols_gm])
    gm_se = np.array([v[1] * 1000.0 for v in ols_gm])
    gm_p  = [v[2] for v in ols_gm]
    wm_b  = np.array([v[0] * 1000.0 for v in ols_wm])
    wm_se = np.array([v[1] * 1000.0 for v in ols_wm])
    wm_p  = [v[2] for v in ols_wm]

    ax_e.grid(axis="y", color="#EFEFEF", lw=0.65, zorder=0)
    ax_e.axhline(0.0, color="#94A3B8", ls=":", lw=0.80, zorder=1)

    # White matter (control compartment)
    ax_e.errorbar(x_age + 0.15, wm_b, yerr=wm_se, color=C_NAVY, ls="--", lw=1.45,
                  marker="s", markersize=4.4, markeredgecolor="white", markeredgewidth=0.45,
                  capsize=2.4, elinewidth=0.80, label="White matter (ctrl)", zorder=3)
    # Gray matter (progressive AD drop!)
    ax_e.errorbar(x_age - 0.15, gm_b, yerr=gm_se, color=C_BRICK, ls="-", lw=1.80,
                  marker="o", markersize=4.8, markeredgecolor="white", markeredgewidth=0.45,
                  capsize=2.4, elinewidth=0.85, label="Gray matter", zorder=4)

    # Clean annotation ONLY on the 12-month gray-matter milestone
    ax_e.text(12.25, gm_b[-1] - gm_se[-1] - 0.30, r"** $\mathit{P}=0.0028$",
              ha="right", va="top", fontsize=7.3, color=C_BRICK)

    ax_e.legend(loc="upper center", bbox_to_anchor=(0.50, 1.04), ncol=2, frameon=False,
                fontsize=6.9, handlelength=1.4, columnspacing=0.9, handletextpad=0.30, borderaxespad=0.0)
    ax_e.set_xticks(x_age)
    ax_e.set_xticklabels(["4 mo", "6 mo", "8 mo", "12 mo"], fontsize=7.6)
    ax_e.set_xlim(3.2, 12.8)
    ax_e.set_ylim(-7.6, 3.6)
    ax_e.set_yticks([-6, -3, 0, 3])
    ax_e.tick_params(axis="y", labelsize=7.5)
    ax_e.set_ylabel(r"$\Delta$ Similarity ($\times 10^{-3}$)" + "\n(5xFAD − WT)", fontsize=7.9)

    pdf_p = f"{OUT}/FigR5_ad_dataset_expansion.pdf"
    png_p = f"{OUT}/FigR5_ad_dataset_expansion.png"
    fig.savefig(pdf_p, dpi=350)
    fig.savefig(png_p, dpi=240)
    plt.close(fig)
    print("Saved Redesigned Fig R5:", pdf_p)


# =============================================================================
# FIGURE R6 (Compiled Response Figure 7):
# LABEL-FIRST Orthogonal Pathology Validation + Massively Decluttered Panels b-c
# =============================================================================
def build_fig_r6():
    # Three crystal-clear representative sections (1 per cohort) showing ground-truth anatomy FIRST!
    df_mtg = pd.read_csv(f"{VIS}/MTG_T4857.csv.gz")
    df_pfc = pd.read_csv(f"{VIS}/PFC_AD_DS_Dec_13_2021_Human4.csv.gz")
    df_m12 = pd.read_csv(f"{VIS}/Mouse12m_5X_522.csv.gz")

    ps_rho  = pd.read_csv(f"{BASE}/per_slice_within_layer_rho.csv")
    df_corr = pd.read_csv(f"{BASE}/within_layer_pathology_correlations.csv")
    ts1     = pd.read_csv(f"{BASE}/miyoshi_table_s1.csv")
    dx_map  = dict(zip(ts1["Seq.ID"].astype(str).str.strip(), ts1["Diagnosis"].astype(str).str.strip()))

    with open(f"{BASE}/corrected_pfc_39donors/pfc_39donors_corrected_summary.json") as f:
        pfc_corr_j = json.load(f)

    # Dynamically compute exact true 10-donor PFC AD-DS within-layer correlations
    pfc_sp = pd.read_csv(
        f"{BASE}/GSE233208_human_pfc_spot_results.csv.gz",
        usecols=["Sample", "annotation", "sim_healthy_top50", "mod_PIG_plaque", "EX_deconv"],
    )
    pfc_sp["Dx_true"] = pfc_sp["Sample"].map(dx_map)
    adds_gm = pfc_sp[
        (pfc_sp["Dx_true"] == "AD_DS") & (~pfc_sp["annotation"].astype(str).str.contains("WM", case=False, na=False))
    ].copy()
    adds_gm["key"] = adds_gm["Sample"].astype(str) + "_" + adds_gm["annotation"].astype(str)
    s_d = adds_gm["sim_healthy_top50"] - adds_gm.groupby("key")["sim_healthy_top50"].transform("mean")
    pfc_pig_rho = float(spearmanr(s_d, adds_gm["mod_PIG_plaque"] - adds_gm.groupby("key")["mod_PIG_plaque"].transform("mean")).statistic)
    pfc_ex_rho  = float(spearmanr(s_d, adds_gm["EX_deconv"] - adds_gm.groupby("key")["EX_deconv"].transform("mean")).statistic)
    pfc_7ct_rho = float(pfc_corr_j["SCimilarity"]["adds_10donors_7ct_depth_pig"]["rho"])

    def get_mtg_rho(metric):
        sub = df_corr[(df_corr["cohort"] == "GSE220442_MTG") & (df_corr["group"] == "AD") & (df_corr["metric"] == metric)]
        return float(sub["within_layer_rho"].values[0])

    fig = plt.figure(figsize=(7.50, 7.95), dpi=350, facecolor="white")

    # =========================================================================
    # PANEL a (TOP ~58%): LABEL-FIRST Spatial Walkthrough (3 cohorts x 4 LARGE cols)
    # Col 0: Published Anatomy Label | Col 1: PIG Plaque | Col 2: DAM Microglia | Col 3: SCimilarity
    # =========================================================================
    panel_title(
        fig, 0.012, 0.990, "a",
        "Published anatomical & pathology labels alongside zero-shot healthy-atlas similarity"
    )

    gs_a = gridspec.GridSpec(3, 4, left=0.090, right=0.986, top=0.938, bottom=0.448, wspace=0.09, hspace=0.11)

    rows_spec = [
        ("Human MTG AD\n(T4857)",        df_mtg, [map_mtg_layer(v) for v in df_mtg["Layer"]], HUMAN_LAYER_COLS, ["L1–L2", "L3–L4", "L5–L6", "WM"]),
        ("Human PFC AD-DS\n(Dec13-H4)",  df_pfc, [map_pfc_layer(v) for v in df_pfc["annotation"]], HUMAN_LAYER_COLS, ["L1–L2", "L3–L4", "L5–L6", "WM"]),
        ("Mouse 5xFAD 12 mo\n(522)",     df_m12, [map_mouse_region(v) for v in df_m12["annotation"]], MOUSE_REG_COLS, ["Other GM", "Cortex", "Hippocampus", "Thalamus", "WM"]),
    ]
    col_headers = [
        ("Published anatomy",  "#222222"),
        ("PIG plaque label",   C_BRICK),
        ("DAM microglia label","#9D174D"),
        ("SCimilarity (zero-shot)", C_NAVY),
    ]

    pos_cols = {}
    for r_i, (rlab, df_r, anat_vals, pal, ord_k) in enumerate(rows_spec):
        for c_i in range(4):
            ax = fig.add_subplot(gs_a[r_i, c_i])
            if c_i == 0:
                plot_categorical_anatomy(ax, df_r, anat_vals, pal, ord_k, fig, scale=0.96)
            elif c_i == 1:
                lo, hi = np.percentile(df_r["mod_PIG_plaque"].to_numpy(), [3, 97])
                plot_spatial(ax, df_r, "mod_PIG_plaque", fig, cmap="YlOrRd", vmin=lo, vmax=hi, scale=0.96)
            elif c_i == 2:
                lo, hi = np.percentile(df_r["mod_DAM_microglia"].to_numpy(), [3, 97])
                plot_spatial(ax, df_r, "mod_DAM_microglia", fig, cmap="PuRd", vmin=lo, vmax=hi, scale=0.96)
            else:
                lo, hi = np.percentile(df_r["sim_healthy_top50"].to_numpy(), [3, 97])
                plot_spatial(ax, df_r, "sim_healthy_top50", fig, cmap="RdYlBu_r", vmin=lo, vmax=hi, scale=0.96)

            if r_i == 0:
                htit, hcol = col_headers[c_i]
                ax.set_title(htit, fontsize=8.4, pad=4.0, color=hcol)
                pos_cols[c_i] = ax.get_position()
            if c_i == 0:
                pos = ax.get_position()
                fig.text(pos.x0 - 0.014, pos.y0 + pos.height / 2.0, rlab,
                         ha="right", va="center", rotation=90, fontsize=7.7, color="#111111")

    # Dashed divider separating published ground-truth & pathology labels (cols 0-2) from our model (col 3)
    x_div = 0.5 * (pos_cols[2].x1 + pos_cols[3].x0)
    fig.add_artist(Line2D([x_div, x_div], [0.445, 0.946], color="#CBD5E1", ls="--", lw=0.90, transform=fig.transFigure))

    # Clean compact legends / colorbars neatly under each column
    y_cb = 0.412
    # Compact two-row anatomical legend beneath Col 0 (Human layers on top, Mouse regions below)
    anat_leg = [
        Patch(facecolor=HUMAN_LAYER_COLS["L1–L2"], label="L1–2"),
        Patch(facecolor=HUMAN_LAYER_COLS["L3–L4"], label="L3–4 / Ctx"),
        Patch(facecolor=HUMAN_LAYER_COLS["L5–L6"], label="L5–6 / Thal"),
        Patch(facecolor=MOUSE_REG_COLS["Hippocampus"], label="Hipp"),
        Patch(facecolor=HUMAN_LAYER_COLS["WM"], label="WM"),
    ]
    cx_c0 = 0.5 * (pos_cols[0].x0 + pos_cols[0].x1)
    fig.legend(handles=anat_leg, loc="center", bbox_to_anchor=(cx_c0 + 0.005, y_cb - 0.004),
               ncol=3, frameon=False, fontsize=6.7, handlelength=0.85, handleheight=0.85,
               columnspacing=0.55, handletextpad=0.28, labelspacing=0.35)

    add_slim_cbar(fig, [pos_cols[1].x0 + 0.010, y_cb, pos_cols[1].width - 0.020, 0.0085],
                  "YlOrRd", 0, 1, label="PIG score", endpoints=["Low", "High"])
    add_slim_cbar(fig, [pos_cols[2].x0 + 0.010, y_cb, pos_cols[2].width - 0.020, 0.0085],
                  "PuRd", 0, 1, label="DAM score", endpoints=["Low", "High"])
    add_slim_cbar(fig, [pos_cols[3].x0 + 0.010, y_cb, pos_cols[3].width - 0.020, 0.0085],
                  "RdYlBu_r", 0, 1, label="Healthy similarity", endpoints=["Low", "High"])

    # =========================================================================
    # PANEL b (Bottom-Left): ULTRA-CLEAN 2-line Mouse 4 -> 12 mo PIG & DAM Progression
    # Replaces 28 crowded boxplots with crystal-clear WT vs 5xFAD curves!
    # =========================================================================
    panel_title(fig, 0.012, 0.340, "b", "Mouse longitudinal pathology coupling (80 slices)")

    ages = ["4mo", "6mo", "8mo", "12mo"]
    x_age = np.array([4, 6, 8, 12])

    ax_b1 = fig.add_axes([0.088, 0.072, 0.195, 0.198])
    ax_b2 = fig.add_axes([0.328, 0.072, 0.195, 0.198])

    for ax_sub, met, stit, show_y in [
        (ax_b1, "mod_PIG_plaque",    "PIG plaque",    True),
        (ax_b2, "mod_DAM_microglia", "DAM microglia", False),
    ]:
        sub = ps_rho[(ps_rho["cohort"] == "5xFAD") & (ps_rho["metric"] == met)]
        wt_m, wt_e, x5_m, x5_e, pvs = [], [], [], [], []
        for a in ages:
            w = sub[(sub["age"] == a) & (sub["group"] == "WT")]["rho"].to_numpy()
            x = sub[(sub["age"] == a) & (sub["group"] == "5X")]["rho"].to_numpy()
            wt_m.append(w.mean()); wt_e.append(w.std(ddof=1) / np.sqrt(len(w)))
            x5_m.append(x.mean()); x5_e.append(x.std(ddof=1) / np.sqrt(len(x)))
            pvs.append(mannwhitneyu(x, w, alternative="two-sided").pvalue)

        ax_sub.grid(axis="y", color="#EFEFEF", lw=0.65, zorder=0)
        ax_sub.axhline(0.0, color="#94A3B8", ls=":", lw=0.75, zorder=1)
        ax_sub.errorbar(x_age, wt_m, yerr=wt_e, color=C_NAVY, ls="--", lw=1.50,
                        marker="o", markersize=4.5, markeredgecolor="white", markeredgewidth=0.45,
                        capsize=2.3, elinewidth=0.80, label="WT (control)", zorder=3)
        ax_sub.errorbar(x_age, x5_m, yerr=x5_e, color=C_BRICK, ls="-", lw=1.80,
                        marker="o", markersize=4.8, markeredgecolor="white", markeredgewidth=0.45,
                        capsize=2.3, elinewidth=0.85, label="5xFAD (AD)", zorder=4)

        for xi, xm, xe, pv in zip(x_age, x5_m, x5_e, pvs):
            if pv < 0.05:
                ax_sub.text(xi, xm - xe - 0.015, p_stars(pv), ha="center", va="top", fontsize=8.0, color=C_BRICK)

        ax_sub.set_title(stit, fontsize=8.4, pad=4.0, color="#111111")
        ax_sub.set_xticks(x_age)
        ax_sub.set_xticklabels(["4", "6", "8", "12"], fontsize=7.6)
        ax_sub.set_xlabel("Age (months)", fontsize=7.9)
        ax_sub.set_xlim(3.2, 12.8)
        ax_sub.set_ylim(-0.50, -0.08)
        ax_sub.set_yticks([-0.45, -0.35, -0.25, -0.15])
        if show_y:
            ax_sub.set_ylabel(r"Within-layer Spearman $\rho$" + "\n(mean ± s.e.m. across slices)", fontsize=8.0)
        else:
            ax_sub.set_yticklabels([])

    # One clean shared 2-item legend cleanly above b1 & b2
    leg_b = [
        Line2D([0], [0], color=C_NAVY, ls="--", lw=1.5, marker="o", markersize=4.5, markeredgecolor="white", label="WT (n = 38 slices)"),
        Line2D([0], [0], color=C_BRICK, ls="-", lw=1.8, marker="o", markersize=4.8, markeredgecolor="white", label="5xFAD (n = 42 slices)"),
    ]
    fig.legend(handles=leg_b, loc="center", bbox_to_anchor=(0.305, 0.302),
               ncol=2, frameon=False, fontsize=7.5, handlelength=1.6, columnspacing=1.2, handletextpad=0.35)

    # =========================================================================
    # PANEL c (Bottom-Right): SINGLE AIRY 5-ROW HUMAN SUMMARY & 7-CT CONTROL
    # =========================================================================
    panel_title(fig, 0.562, 0.340, "c", "Human cohorts & 7-cell-type control")
    ax_c = fig.add_axes([0.742, 0.072, 0.240, 0.205])

    bars = [
        ("MTG AD: PIG plaque",       get_mtg_rho("mod_PIG_plaque"),    C_BRICK),
        ("MTG AD: DAM microglia",    get_mtg_rho("mod_DAM_microglia"), C_BRICK),
        ("PFC AD-DS: PIG plaque",    pfc_pig_rho,                      C_OCHRE),
        ("PFC AD-DS: PIG\n(7-CT + depth adj.)", pfc_7ct_rho,           C_PURPLE),
        ("PFC AD-DS: EX neuron\n(healthy control)", pfc_ex_rho,        C_NAVY),
    ]
    ys = np.arange(len(bars))[::-1]
    ax_c.grid(axis="x", color="#EFEFEF", lw=0.65, zorder=0)
    ax_c.axvline(0.0, color="#333333", lw=0.75, zorder=2)
    ax_c.barh(ys, [b[1] for b in bars], height=0.58, color=[b[2] for b in bars], edgecolor="none", zorder=3)
    for yv, (_, val, _) in zip(ys, bars):
        ha = "right" if val < 0 else "left"
        dx = -0.028 if val < 0 else 0.028
        ax_c.text(val + dx, yv, f"{val:+.2f}", ha=ha, va="center", fontsize=7.6, color="#111111")

    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([b[0] for b in bars], fontsize=7.5, color="#111111")
    ax_c.set_xlim(-0.74, 0.64)
    ax_c.set_xticks([-0.5, -0.25, 0.0, 0.25, 0.5])
    ax_c.set_xticklabels(["−0.5", "", "0", "", "+0.5"], fontsize=7.5)
    ax_c.set_xlabel(r"Within-layer Spearman $\rho$", fontsize=8.0)

    pdf_p = f"{OUT}/FigR6_ad_orthogonal_validation.pdf"
    png_p = f"{OUT}/FigR6_ad_orthogonal_validation.png"
    fig.savefig(pdf_p, dpi=350)
    fig.savefig(png_p, dpi=240)
    plt.close(fig)
    print("Saved Redesigned Fig R6:", pdf_p)


if __name__ == "__main__":
    build_fig_r5()
    build_fig_r6()
