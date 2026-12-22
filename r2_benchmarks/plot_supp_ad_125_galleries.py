#!/usr/bin/env python3
r"""
Generate full-coverage Supplementary Response Figures S1-S3 visualizing ALL remaining
119 public AD Visium sections (39 Human PFC + 80 Mouse 5xFAD) alongside the 6 Human MTG
sections already shown in Response Figure R5a -> 125 / 125 sections 100% visualized!

Strict nature-scientific-figure-design True-Print 1x standards:
  - Canvas: 7.50 x 8.65 in @ 350 DPI (inserts at width=1.0\linewidth with zero shrink!)
  - Genuine Arial everywhere, pdf.fonttype=42, bold ONLY panel letters (14 pt)
  - Shared RdYlBu_r scale (3rd-97th percentile per cohort, matching Manuscript Fig. 6 & Fig. R5)
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
})

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
BASE = os.environ.get("SCRET_AD_RESULTS_DIR", os.path.join(RESULTS_ROOT, "ad_validation"))
OUT  = os.environ.get("SCRET_FIGURES_DIR", os.path.join(RESULTS_ROOT, "figures"))
os.makedirs(OUT, exist_ok=True)

C_NAVY  = "#1F5A8A"
C_OCHRE = "#C4732A"
C_ROSE  = "#C97A73"
C_BRICK = "#B83A2D"


def fast_spot_size(ax, x, y, fig, scale=0.92):
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    w_pt, h_pt = bbox.width * 72.0, bbox.height * 72.0
    xr = max(float(np.ptp(x)), 1.0)
    yr = max(float(np.ptp(y)), 1.0)
    # Fast subsample nearest-neighbor spacing
    pts = np.column_stack([x, y])
    step = max(1, len(pts) // 120)
    sub = pts[::step]
    dmat = np.sqrt(((sub[:, None, :] - pts[None, :, :]) ** 2).sum(axis=2))
    dmat[dmat == 0] = np.inf
    nn = float(np.median(np.min(dmat, axis=1)))
    ppu = min(w_pt / (xr * 1.06), h_pt / (yr * 1.06))
    diam = nn * ppu * scale
    return max(0.35, min(6.5, (diam ** 2) * 0.78))


def draw_slice(ax, df, fig, vmin, vmax, title, title_col, title_fs=6.8):
    x = df["imagecol"].to_numpy()
    y = -df["imagerow"].to_numpy()
    xr, yr = max(float(np.ptp(x)), 1.0), max(float(np.ptp(y)), 1.0)
    ax.set_xlim(x.min() - xr * 0.04, x.max() + xr * 0.04)
    ax.set_ylim(y.min() - yr * 0.04, y.max() + yr * 0.04)
    ax.set_aspect("equal")
    ax.axis("off")
    s = fast_spot_size(ax, x, y, fig)
    ax.scatter(x, y, c=df["sim_healthy_top50"].to_numpy(), cmap="RdYlBu_r",
               vmin=vmin, vmax=vmax, s=s, linewidths=0, marker="o", rasterized=True)
    ax.set_title(title, fontsize=title_fs, pad=1.8, color=title_col)


def add_cbar(fig, rect, vmin, vmax, label="Healthy-atlas cosine similarity (Top-50)"):
    cax = fig.add_axes(rect)
    sm = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap="RdYlBu_r")
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor("#444444")
    mid = (vmin + vmax) / 2.0
    cb.set_ticks([vmin, mid, vmax])
    cb.set_ticklabels([f"{vmin:.2f}", f"{mid:.2f}", f"{vmax:.2f}"])
    cb.ax.tick_params(labelsize=7.5, length=2.4, width=0.55, pad=2.0, colors="#111111")
    cb.ax.set_xlabel(label, fontsize=8.0, labelpad=2.5, color="#111111")


def shorten_pfc(s):
    # e.g., Dec_13_2021_Human5 -> Dec13-H5; Nov_24_2021_VisiumHuman_13 -> Nov24-H13; Oct_2021_1 -> Oct21-1
    s = s.replace("Dec_13_2021_Human", "Dec13-H")
    s = s.replace("Dec_20_2021_Human", "Dec20-H")
    s = s.replace("Nov_24_2021_VisiumHuman_", "Nov24-H")
    s = s.replace("Oct_2021_", "Oct21-")
    return s


def build_s1_pfc_all39():
    pfc = pd.read_csv(f"{BASE}/GSE233208_human_pfc_spot_results.csv.gz",
                      usecols=["Sample", "Diagnosis", "imagerow", "imagecol", "sim_healthy_top50"])
    vmin, vmax = np.percentile(pfc["sim_healthy_top50"].to_numpy(), [3, 97])

    # Exact clean 5-row x 8-col layout: Rows 0-1 = Control (15), Row 2 = earlyAD (8), Row 3 = AD (8), Row 4 = AD_DS (8)
    diag_order = [
        ("Control", "Control (n = 15)", C_NAVY,  [0, 1]),
        ("earlyAD", "earlyAD (n = 8)",  C_OCHRE, [2]),
        ("AD",      "AD (n = 8)",       C_ROSE,  [3]),
        ("AD_DS",   "AD-DS (n = 8)",    C_BRICK, [4]),
    ]

    fig = plt.figure(figsize=(7.50, 8.65), dpi=300, facecolor="white")
    fig.text(0.015, 0.985, "Complete Human PFC Visium gallery (GSE233208; all 39 sections across 32 donors)",
             fontsize=9.6, fontweight="normal", ha="left", va="top", color="#111111")

    gs = gridspec.GridSpec(5, 8, left=0.055, right=0.988, top=0.942, bottom=0.088, wspace=0.06, hspace=0.22)
    fig.canvas.draw()

    row_labels = [
        (0.5, "Control\n(15 sections)", C_NAVY),
        (2.0, "earlyAD\n(8)", C_OCHRE),
        (3.0, "AD\n(8)", C_ROSE),
        (4.0, "AD-DS\n(8)", C_BRICK),
    ]

    for diag_key, _, col, rows in diag_order:
        sub = pfc[pfc["Diagnosis"] == diag_key]
        samples = sorted(sub["Sample"].unique().tolist())
        for idx, smp in enumerate(samples):
            r = rows[0] + idx // 8
            c = idx % 8
            ax = fig.add_subplot(gs[r, c])
            draw_slice(ax, sub[sub["Sample"] == smp], fig, vmin, vmax, shorten_pfc(smp), col, title_fs=6.5)

    # Row group labels along left margin
    for r_mid, r_txt, col in row_labels:
        # Compute figure y coordinate of row center
        r_int = int(r_mid)
        if r_mid == 0.5:
            p0 = gs[0, 0].get_position(fig)
            p1 = gs[1, 0].get_position(fig)
            yc = 0.5 * (p0.y1 + p1.y0)
        else:
            p = gs[r_int, 0].get_position(fig)
            yc = 0.5 * (p.y1 + p.y0)
        fig.text(0.026, yc, r_txt, rotation=90, ha="center", va="center", fontsize=7.6, color=col)

    # Subtle horizontal dividers separating diagnosis cohorts
    for r_above in [1, 2, 3]:
        pa = gs[r_above, 0].get_position(fig)
        pb = gs[r_above + 1, 0].get_position(fig)
        ym = 0.5 * (pa.y0 + pb.y1) + 0.008
        fig.add_artist(plt.Line2D([0.052, 0.988], [ym, ym], color="#E2E8F0", lw=0.75, transform=fig.transFigure))

    add_cbar(fig, [0.30, 0.044, 0.40, 0.010], vmin, vmax)

    pdf_p = f"{OUT}/FigS1_pfc_all39_slices.pdf"
    png_p = f"{OUT}/FigS1_pfc_all39_slices.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=220)
    plt.close(fig)
    print("Saved:", pdf_p)


def build_mouse_gallery(m5x, ages_pair, panel_titles, out_stem, vmin, vmax):
    fig = plt.figure(figsize=(7.50, 8.65), dpi=300, facecolor="white")
    fig.canvas.draw()

    bands = [
        (ages_pair[0], "a", panel_titles[0], 0.986, 0.946, 0.542),
        (ages_pair[1], "b", panel_titles[1], 0.512, 0.472, 0.072),
    ]

    for age_key, let, tit, y_head, y_top, y_bot in bands:
        fig.text(0.012, y_head, let, fontsize=14.0, fontweight="bold", ha="left", va="top", color="#000000")
        fig.text(0.040, y_head - 0.003, tit, fontsize=9.5, fontweight="normal", ha="left", va="top", color="#111111")

        gs = gridspec.GridSpec(4, 5, left=0.052, right=0.988, top=y_top, bottom=y_bot, wspace=0.06, hspace=0.26)
        sub = m5x[m5x["Age"] == age_key]
        wt_ids = sorted(sub[sub["Condition"] == "WT"]["SAMPLE"].unique().tolist())
        x5_ids = sorted(sub[sub["Condition"] == "5X"]["SAMPLE"].unique().tolist())
        ordered = [(s, "WT", C_NAVY) for s in wt_ids] + [(s, "5xFAD", C_BRICK) for s in x5_ids]

        for idx, (smp, cond_lbl, col) in enumerate(ordered):
            r, c = idx // 5, idx % 5
            ax = fig.add_subplot(gs[r, c])
            draw_slice(ax, sub[sub["SAMPLE"] == smp], fig, vmin, vmax, f"{cond_lbl} {smp}", col, title_fs=7.0)

        # Left margin WT / 5xFAD label
        p_top = gs[0, 0].get_position(fig)
        p_mid = gs[1, 0].get_position(fig)
        p_m2  = gs[2, 0].get_position(fig)
        p_bot = gs[3, 0].get_position(fig)
        if len(wt_ids) == 10:
            fig.text(0.024, 0.5 * (p_top.y1 + p_mid.y0), "WT\n(n=10)", rotation=90, ha="center", va="center", fontsize=7.6, color=C_NAVY)
            fig.text(0.024, 0.5 * (p_m2.y1 + p_bot.y0), "5xFAD\n(n=10)", rotation=90, ha="center", va="center", fontsize=7.6, color=C_BRICK)
            ym = 0.5 * (p_mid.y0 + p_m2.y1) + 0.007
            fig.add_artist(plt.Line2D([0.050, 0.988], [ym, ym], color="#E2E8F0", lw=0.75, ls="--", transform=fig.transFigure))
        else:
            fig.text(0.024, 0.5 * (p_top.y1 + p_mid.y0), "WT (8) +\n5xFAD (2)", rotation=90, ha="center", va="center", fontsize=7.2, color=C_NAVY)
            fig.text(0.024, 0.5 * (p_m2.y1 + p_bot.y0), "5xFAD\n(10 more)", rotation=90, ha="center", va="center", fontsize=7.3, color=C_BRICK)
            # Clean vertical dashed divider between WT 714 (col 2) and 5xFAD 222 (col 3) on row 1
            p_c2 = gs[1, 2].get_position(fig)
            p_c3 = gs[1, 3].get_position(fig)
            xv = 0.5 * (p_c2.x1 + p_c3.x0)
            fig.add_artist(plt.Line2D([xv, xv], [p_c2.y0, p_c2.y1 + 0.012], color="#CBD5E1", lw=0.85, ls="--", transform=fig.transFigure))

    add_cbar(fig, [0.30, 0.034, 0.40, 0.0095], vmin, vmax)

    pdf_p = f"{OUT}/{out_stem}.pdf"
    png_p = f"{OUT}/{out_stem}.png"
    fig.savefig(pdf_p, dpi=300)
    fig.savefig(png_p, dpi=220)
    plt.close(fig)
    print("Saved:", pdf_p)


def main():
    build_s1_pfc_all39()
    m5x = pd.read_csv(f"{BASE}/GSE233208_5xfad_spot_results.csv.gz",
                      usecols=["SAMPLE", "Age", "Condition", "imagerow", "imagecol", "sim_healthy_top50"])
    vmin, vmax = np.percentile(m5x["sim_healthy_top50"].to_numpy(), [3, 97])
    build_mouse_gallery(
        m5x, ("4mo", "6mo"),
        ("Mouse 4-month coronal sections (GSE233208; 10 WT vs. 10 5xFAD)",
         "Mouse 6-month coronal sections (GSE233208; 10 WT vs. 10 5xFAD)"),
        "FigS2_mouse_4mo_6mo_all40", vmin, vmax
    )
    build_mouse_gallery(
        m5x, ("8mo", "12mo"),
        ("Mouse 8-month coronal sections (GSE233208; 10 WT vs. 10 5xFAD)",
         "Mouse 12-month coronal sections (GSE233208; 8 WT vs. 12 5xFAD)"),
        "FigS3_mouse_8mo_12mo_all40", vmin, vmax
    )


if __name__ == "__main__":
    main()
