#!/usr/bin/env python3
"""Reproduce R2 Supplementary Figure (Response Figs R6-R8): Independent AD spatial validation.

Reads bundled multi-model summaries across 125 independent AD spatial slices
(GSE220442 human MTG, GSE233208 human PFC & mouse 5xFAD longitudinal 4-12 mo, and
Miyoshi/Visium-SPG IHC plaque-staining cohorts) and renders:
  - Panel a: Gray-matter vs. white-matter retrieval similarity separation across 45 human slices
  - Panel b: Longitudinal 5xFAD vs. WT Cohen's d across brain regions (4-12 months)
  - Panel c: Visium-SPG within-domain vs. depth-adjusted Spearman ρ with IHC amyloid/PIG scores
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

MODEL_COLORS = {
    "SCimilarity": "#1F4E79",
    "scimilarity": "#1F4E79",
    "CellPLM": "#2D8A68",
    "cellplm": "#2D8A68",
    "scGPT": "#D98A4E",
    "scgpt": "#D98A4E",
    "Geneformer": "#7B5AA6",
    "geneformer": "#7B5AA6",
}


def plot_ad_validation(gm_csv: Path, xfad_csv: Path, spg_json: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    gm = pd.read_csv(gm_csv)
    xf = pd.read_csv(xfad_csv)
    spg = json.load(open(spg_json))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), dpi=300)

    # Panel a: GM - WM similarity delta across 45 human slices
    ax0 = axes[0]
    gm["delta"] = gm["gm"] - gm["wm"]
    models_a = sorted(gm["model"].unique())
    data_a = [gm[gm["model"] == m]["delta"].dropna().to_numpy(dtype=float) for m in models_a]
    bp = ax0.boxplot(data_a, patch_artist=True, widths=0.52, medianprops={"color": "#111827", "lw": 1.1})
    for patch, m in zip(bp["boxes"], models_a):
        patch.set_facecolor(MODEL_COLORS.get(m, "#4A90C2"))
        patch.set_alpha(0.78)
    ax0.axhline(0.0, color="#C0392B", linestyle="--", lw=0.8)
    ax0.set_xticks(range(1, len(models_a) + 1))
    ax0.set_xticklabels(models_a, rotation=22, ha="right", fontsize=7.0)
    ax0.set_ylabel("GM − WM Similarity (45 human slices)")
    ax0.set_title("a. Cortical vs. WM Separation", fontsize=8.5, fontweight="bold")
    ax0.grid(axis="y", linestyle=":", alpha=0.35)

    # Panel b: 5xFAD longitudinal Cohen's d (mean across regions per age)
    ax1 = axes[1]
    ages = ["4mo", "6mo", "8mo", "12mo"]
    for m in sorted(xf["model"].unique()):
        sub = xf[xf["model"] == m].groupby("age")["cohens_d"].mean()
        ys = [float(sub.get(a, np.nan)) for a in ages]
        ax1.plot(ages, ys, marker="o", lw=1.6, markersize=4.5, color=MODEL_COLORS.get(m, "#4A90C2"), label=m)
    ax1.axhline(0.0, color="#6B7280", linestyle="--", lw=0.8)
    ax1.set_xlabel("Mouse 5xFAD Age")
    ax1.set_ylabel("Mean 5xFAD vs. WT Cohen's d")
    ax1.set_title("b. Longitudinal 5xFAD Trajectory", fontsize=8.5, fontweight="bold")
    ax1.legend(loc="best", frameon=False, fontsize=6.6)
    ax1.grid(True, linestyle=":", alpha=0.35)

    # Panel c: Visium-SPG IHC pooled Spearman rho (domain-residualized vs depth-adjusted)
    ax2 = axes[2]
    spg_models = [k for k in ["scimilarity", "cellplm", "scgpt", "geneformer"] if k in spg]
    disp = {"scimilarity": "SCimilarity", "cellplm": "CellPLM", "scgpt": "scGPT", "geneformer": "Geneformer"}
    x = np.arange(len(spg_models))
    dom_pab = [float(spg[m]["pooled_sim_dom_vs_PAbeta"]["rho"]) for m in spg_models]
    dadj_pab = [float(spg[m]["pooled_sim_dadj_vs_PAbeta"]["rho"]) for m in spg_models]
    dom_pig = [float(spg[m]["sim_vs_PIG_dom_rho"]) for m in spg_models]
    w = 0.25
    ax2.bar(x - w, dom_pig, width=w, color="#1F4E79", label="vs. PIG (dom)")
    ax2.bar(x, dom_pab, width=w, color="#D98A4E", label="vs. Aβ IHC (dom)")
    ax2.bar(x + w, dadj_pab, width=w, color="#93B8D7", label="vs. Aβ IHC (depth-adj)")
    ax2.axhline(0.0, color="#111827", lw=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels([disp[m] for m in spg_models], rotation=22, ha="right", fontsize=7.0)
    ax2.set_ylabel("Pooled Spearman ρ")
    ax2.set_ylim(-0.185, 0.115)
    ax2.set_title("c. Visium-SPG IHC & PIG Coupling", fontsize=8.5, fontweight="bold")
    ax2.legend(loc="upper left", frameon=False, fontsize=6.1)
    ax2.grid(axis="y", linestyle=":", alpha=0.35)

    fig.suptitle("R2 Supplementary Figure (Figs R6–R8): Independent AD Spatial Validation Across 125 Slices & IHC", fontsize=9.6, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.30, top=0.85, bottom=0.20, left=0.07, right=0.98)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot R2 Independent AD Public Validation Supplementary Figure.")
    parser.add_argument("--gm-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_r2_ad_gm_wm_45slices.csv")
    parser.add_argument("--xfad-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_r2_ad_5xfad_region_age.csv")
    parser.add_argument("--spg-json", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_r2_ad_visium_spg_ihc.json")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_r2_ad_public_validation.pdf")
    args = parser.parse_args()
    print("Saved", plot_ad_validation(args.gm_csv, args.xfad_csv, args.spg_json, args.out))


if __name__ == "__main__":
    main()
