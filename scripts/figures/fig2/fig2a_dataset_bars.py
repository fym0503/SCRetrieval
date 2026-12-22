#!/usr/bin/env python3
"""Reproduce Main Figure 2a: Per-dataset retrieval accuracy, diversity, and fairness bars.

Reads ``results/source_data/fig2/fig2_benchmark_8ds_12methods.csv`` (96 method x dataset
rows reflecting the R2 bug-fixed benchmark) and renders the 2x4 grid matching Manuscript
Figure 2a and Response Figure R2a.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, SOURCE_DATA_DIR, apply_nature_style, save_figure

METHOD_COLORS = {
    "SCimilarity": "#2F80B8",
    "scFoundation": "#67A9CF",
    "UCE": "#008B9B",
    "scGPT": "#46B5C9",
    "scMuLan": "#7FC9D6",
    "CellPLM": "#A8DCE4",
    "Geneformer": "#C5E8EE",
    "CellFishing.jl": "#7A5230",
    "scVI": "#A66E38",
    "LDVAE": "#C59052",
    "CellBlast": "#DAB07A",
    "PCA": "#EAD0A8",
}

DATASETS = [
    ("Pancreas", "Pancreas (platform)"),
    ("PBMC-Ding", "PBMC-Ding (platform)"),
    ("Arterial-Aorta", "Arterial-Aorta (Slide-seq)"),
    ("Arterial-RCA", "Arterial-RCA (Slide-seq)"),
    ("Tabula-Sapiens", "Tabula (species)"),
    ("Cerebellum-dev", "Cerebellum-dev (species)"),
    ("Muscle-Aging", "Muscle-Aging (species)"),
    ("Limb-Embryo", "Limb-Embryo (Visium)"),
]

FM_ORDER = ["SCimilarity", "scFoundation", "UCE", "scGPT", "scMuLan", "CellPLM", "Geneformer"]
TM_ORDER = ["CellFishing.jl", "scVI", "LDVAE", "CellBlast", "PCA"]
METHOD_ORDER = FM_ORDER + TM_ORDER


def plot_fig2a(input_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    df = pd.read_csv(input_csv)

    acc_col = "r2_accuracy_official" if "r2_accuracy_official" in df.columns else "r2_accuracy_composite"
    div_col = "r2_diversity_official" if "r2_diversity_official" in df.columns else "r2_diversity_composite"
    fair_col = "r2_fairness_official" if "r2_fairness_official" in df.columns else "r2_fairness"

    fig = plt.figure(figsize=(8.8, 5.1), dpi=300)
    gs = gridspec.GridSpec(2, 4, left=0.075, right=0.985, top=0.83, bottom=0.09, wspace=0.28, hspace=0.36)

    metrics = [(acc_col, "Acc"), (div_col, "Div"), (fair_col, "Fair")]
    n_methods = len(METHOD_ORDER)
    bar_w = 0.74 / n_methods

    for idx, (ds_key, ds_title) in enumerate(DATASETS):
        ax = fig.add_subplot(gs[idx // 4, idx % 4])
        sub = df[df["dataset"] == ds_key].set_index("method")

        x_centers = np.arange(len(metrics))
        for m_i, method in enumerate(METHOD_ORDER):
            if method not in sub.index:
                continue
            vals = [float(sub.loc[method, col]) for col, _ in metrics]
            offsets = x_centers + (m_i - (n_methods - 1) / 2.0) * bar_w
            ax.bar(
                offsets,
                vals,
                width=bar_w * 0.92,
                color=METHOD_COLORS[method],
                edgecolor="#222222",
                linewidth=0.28,
            )

        ax.set_xticks(x_centers)
        ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=7.4)
        ax.set_ylim(0.0, 1.05)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_title(ds_title, fontsize=7.8, pad=4)
        ax.grid(axis="y", linestyle=":", linewidth=0.45, color="#CBD5E1", alpha=0.8)
        ax.set_axisbelow(True)
        if idx % 4 == 0:
            ax.set_ylabel("Composite Score", fontsize=8.0)

    fm_handles = [Patch(facecolor=METHOD_COLORS[m], edgecolor="#222222", lw=0.4, label=m) for m in FM_ORDER]
    tm_handles = [Patch(facecolor=METHOD_COLORS[m], edgecolor="#222222", lw=0.4, label=m) for m in TM_ORDER]
    fig.legend(
        handles=fm_handles,
        title="Foundation models",
        title_fontsize=7.6,
        loc="upper center",
        bbox_to_anchor=(0.35, 0.99),
        ncol=4,
        frameon=False,
        fontsize=7.0,
        handlelength=1.1,
        columnspacing=0.9,
    )
    fig.legend(
        handles=tm_handles,
        title="Traditional models",
        title_fontsize=7.6,
        loc="upper center",
        bbox_to_anchor=(0.79, 0.99),
        ncol=3,
        frameon=False,
        fontsize=7.0,
        handlelength=1.1,
        columnspacing=0.9,
    )
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 2a (per-dataset benchmark bars).")
    parser.add_argument(
        "--input",
        type=Path,
        default=SOURCE_DATA_DIR / "fig2" / "fig2_benchmark_8ds_12methods.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig2" / "fig2a_dataset_bars.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig2a(args.input, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
