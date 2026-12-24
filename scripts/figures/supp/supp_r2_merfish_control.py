#!/usr/bin/env python3
"""Reproduce R2 Supplementary Figure (Response Fig R4): MERFISH 295-gene panel decomposition control.

Reads ``results/source_data/supp/supp_r2_merfish_295_control.csv`` and decomposes the
scRNA-to-MERFISH accuracy drop into (i) gene-panel truncation (Full transcriptome ->
in-silico 291-gene panel) and (ii) cross-modality technical shift (291-gene scRNA ->
real ADHC1 295-gene MERFISH) across retrieval methods.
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

COND_ORDER = ["sc_inhouse_Full", "sc_inhouse_panel_291g", "ADHC1_MERFISH_295g"]
COND_LABELS = ["scRNA (Full)", "scRNA (291-gene panel)", "MERFISH (295-gene)"]
COND_COLORS = ["#1F4E79", "#5B9BD5", "#D98A4E"]


def plot_merfish_control(csv_path: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.6)
    df = pd.read_csv(csv_path)
    # Prefer Full_1M_AD_Atlas where available, fallback to Shared_100k_Atlas
    settings = df["setting"].unique().tolist()
    widths = [max(1.2, float(df[df["setting"] == s]["model"].nunique())) for s in settings]
    fig, axes = plt.subplots(1, len(settings), figsize=(11.2, 4.2), dpi=300, sharey=True, gridspec_kw={"width_ratios": widths})
    if len(settings) == 1:
        axes = [axes]

    handles_lbls = None
    for ax, stg in zip(axes, settings):
        sub = df[df["setting"] == stg]
        models = sub.groupby("model")["Acc_Composite"].max().sort_values(ascending=False).index.tolist()
        x = np.arange(len(models))
        w = 0.24
        for idx, (cond, lbl, col) in enumerate(zip(COND_ORDER, COND_LABELS, COND_COLORS)):
            vals = []
            for m in models:
                row = sub[(sub["model"] == m) & (sub["query_condition"] == cond)]
                vals.append(float(row["Acc_Composite"].iloc[0]) if len(row) else np.nan)
            ax.bar(x + (idx - 1) * w, vals, width=w, color=col, edgecolor="#1F2933", lw=0.4, label=lbl)
        if handles_lbls is None:
            handles_lbls = ax.get_legend_handles_labels()
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=28, ha="right", fontsize=7.2)
        ax.set_xlim(-0.55, len(models) - 0.45)
        ax.set_ylim(0, 1.05)
        ax.set_title(stg.replace("_", " "), fontsize=8.6, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.35)
    axes[0].set_ylabel("Retrieval Accuracy Composite")
    if handles_lbls:
        fig.legend(*handles_lbls, loc="upper center", bbox_to_anchor=(0.52, 0.92), ncol=3, frameon=False, fontsize=7.4)
    fig.suptitle("R2 Supplementary Figure (Fig R4): Targeted 295-Gene Panel vs. Cross-Modality Shift", fontsize=9.6, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.14, top=0.80, bottom=0.22, left=0.07, right=0.98)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot R2 MERFISH 295-Gene Panel Control Supplementary Figure.")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_r2_merfish_295_control.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_r2_merfish_295_control.pdf")
    args = parser.parse_args()
    print("Saved", plot_merfish_control(args.input, args.out))


if __name__ == "__main__":
    main()
