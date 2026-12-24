#!/usr/bin/env python3
"""Reproduce R2 Supplementary Figure (Response Fig R1): End-to-end annotation vs. retrieval across 5 regimes.

Reads ``results/source_data/supp/supp_r2_end2end_5regimes.csv`` and
``results/source_data/supp/supp_r2_large_atlas_ontology.csv`` and compares established
label-transfer classifiers (CellTypist, scANVI/scArches), fine-tuned FMs (scGPT, Geneformer),
and frozen retrieval FMs across Pancreas, PBMC-2026, Cerebellum-dev, Arterial-Aorta, and the
6-organ Multi-Organ Atlas (exact & Cell Ontology lineage accuracy + compute cost).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

CAT_COLORS = {
    "Established classifier": "#C46D28",
    "Fine-tuned FM": "#7B5AA6",
    "Frozen retrieval FM": "#2B5B84",
    "Traditional retrieval": "#6B7280",
}


def plot_r2_end2end(regimes_csv: Path, atlas_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    df = pd.read_csv(regimes_csv).sort_values("mean5_acc", ascending=True).reset_index(drop=True)
    adf = pd.read_csv(atlas_csv).sort_values("lineage_acc", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.15, 1.05]})

    # Panel a: 5-regime heatmap
    ax0 = axes[0]
    cols = ["Pancreas_acc", "PBMC-2026_acc", "Cerebellum-dev_acc", "Arterial-Aorta_acc", "MultiOrgan_lin_acc"]
    short = ["Pancreas", "PBMC-2026", "Cerebellum", "Aorta", "6-Organ\n(Lineage)"]
    mat = df[cols].to_numpy(dtype=float)[::-1]
    wfs = df["workflow"].tolist()[::-1]
    im = ax0.imshow(mat, cmap="YlGnBu", vmin=0.05, vmax=0.98, aspect="auto")
    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            ax0.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6.2, color="white" if v > 0.65 else "#111827")
    ax0.set_xticks(range(len(short)))
    ax0.set_xticklabels(short, fontsize=6.8)
    ax0.set_yticks(range(len(wfs)))
    ax0.set_yticklabels(wfs, fontsize=6.8)
    ax0.set_title("a. Accuracy Across 5 Regimes", fontsize=8.5, fontweight="bold")

    # Panel b: 5-regime mean accuracy bars
    ax1 = axes[1]
    y = np.arange(len(df))
    bar_colors = [CAT_COLORS.get(c, "#2B5B84") for c in df["workflow_category"]]
    ax1.barh(y, df["mean5_acc"].to_numpy(dtype=float), color=bar_colors, edgecolor="#1F2933", linewidth=0.4, alpha=0.88)
    for yi, v in zip(y, df["mean5_acc"]):
        ax1.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=6.2)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["workflow"], fontsize=6.6)
    ax1.set_xlim(0, 0.98)
    ax1.set_xlabel("Mean 5-Regime Accuracy")
    ax1.set_title("b. Overall 5-Regime Mean", fontsize=8.5, fontweight="bold")
    ax1.grid(axis="x", linestyle=":", alpha=0.35)

    # Panel c: Large Atlas exact vs lineage accuracy
    ax2 = axes[2]
    ya = np.arange(len(adf))
    ax2.barh(ya - 0.18, adf["exact_acc"].to_numpy(dtype=float), height=0.34, color="#93B8D7", edgecolor="#1F2933", lw=0.35, label="Exact CL")
    ax2.barh(ya + 0.18, adf["lineage_acc"].to_numpy(dtype=float), height=0.34, color="#1F4E79", edgecolor="#1F2933", lw=0.35, label="Lineage CL")
    ax2.set_yticks(ya)
    ax2.set_yticklabels(adf["method"], fontsize=6.4)
    ax2.set_xlim(0, 1.0)
    ax2.set_xlabel("Accuracy (6-Organ Atlas)")
    ax2.set_title("c. Cell Ontology Granularity", fontsize=8.5, fontweight="bold", pad=16)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False, fontsize=6.5)
    ax2.grid(axis="x", linestyle=":", alpha=0.35)

    fig.suptitle("R2 Supplementary Figure (Fig R1): End-to-End Label Transfer vs. Retrieval Benchmarks", fontsize=9.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.68, top=0.84, bottom=0.14, left=0.15, right=0.98)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot R2 End-to-End Annotation Supplementary Figure.")
    parser.add_argument("--regimes-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_r2_end2end_5regimes.csv")
    parser.add_argument("--atlas-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_r2_large_atlas_ontology.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_r2_end2end_annotation.pdf")
    args = parser.parse_args()
    print("Saved", plot_r2_end2end(args.regimes_csv, args.atlas_csv, args.out))


if __name__ == "__main__":
    main()
