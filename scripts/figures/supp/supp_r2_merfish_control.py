#!/usr/bin/env python3
"""Reproduce R2 Supplementary Figure (Response Fig R5): MERFISH 291-gene panel decomposition control.

Reads ``results/source_data/supp/supp_r2_merfish_295_control.csv`` (30 rows including
asymmetric full-gene and symmetric 291-gene zero-shot FM references) and decomposes the
snRNA-to-MERFISH accuracy drop into (i) gene-panel truncation (Full transcriptome ->
in-silico 291-gene panel) and (ii) cross-modality technical shift (291-gene snRNA ->
real ADHC1 MERFISH) across retrieval methods.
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

COND_BUCKETS = [
    ("Full snRNA-seq", ("sc_inhouse_Full", "Yang2022_Public_Full"), "#1F4E79"),
    ("291-gene snRNA-seq", ("sc_inhouse_panel_291g", "Yang2022_Public_panel_291g"), "#5B9BD5"),
    ("ADHC1 MERFISH", ("ADHC1_MERFISH_295g", "ADHC1_MERFISH_291g"), "#D98A4E"),
]
SETTING_TITLES = {
    "Full_1M_AD_Atlas": "Full 1M AD Atlas\n(Full-Gene Ref)",
    "LOSO_895k_Atlas": "LOSO 895k Atlas\n(External Query)",
    "Stratified_100k_Atlas": "Stratified 100k Atlas\n(Asymmetric Full Ref)",
    "Stratified_100k_Sym291": "Stratified 100k Atlas\n(Symmetric 291-Gene Ref)",
}


def plot_merfish_control(csv_path: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    df = pd.read_csv(csv_path)
    settings = [s for s in SETTING_TITLES if s in set(df["setting"])]
    for s in df["setting"].unique():
        if s not in settings:
            settings.append(s)
    widths = [max(1.35, float(df[df["setting"] == s]["model"].nunique())) for s in settings]
    fig, axes = plt.subplots(1, len(settings), figsize=(12.2, 4.35), dpi=300, sharey=True, gridspec_kw={"width_ratios": widths})
    if len(settings) == 1:
        axes = [axes]

    handles_lbls = None
    letters = "abcdef"
    for p_idx, (ax, stg) in enumerate(zip(axes, settings)):
        sub = df[df["setting"] == stg]
        models = sub.groupby("model")["Acc_Composite"].max().sort_values(ascending=False).index.tolist()
        x = np.arange(len(models))
        # Determine which condition buckets actually have values in this setting (avoids empty bar gap on Sym291)
        active_buckets = [
            (lbl, conds, col)
            for (lbl, conds, col) in COND_BUCKETS
            if sub["query_condition"].isin(conds).any()
        ]
        n_b = len(active_buckets)
        w = 0.25 if n_b == 3 else 0.30
        offsets = (np.arange(n_b) - (n_b - 1) / 2.0) * w
        for offset, (lbl, conds, col) in zip(offsets, active_buckets):
            vals = []
            for m in models:
                row = sub[(sub["model"] == m) & (sub["query_condition"].isin(conds))]
                vals.append(float(row["Acc_Composite"].iloc[0]) if len(row) else np.nan)
            ax.bar(x + offset, vals, width=w, color=col, edgecolor="#1F2933", lw=0.4, label=lbl)
        if handles_lbls is None and n_b == len(COND_BUCKETS):
            handles_lbls = ax.get_legend_handles_labels()
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=28, ha="right", fontsize=7.0)
        ax.set_xlim(-0.55, len(models) - 0.45)
        ax.set_ylim(0, 1.06)
        ax.set_title(SETTING_TITLES.get(stg, stg.replace("_", " ")), fontsize=8.3, fontweight="normal", pad=8)
        ax.text(-0.02, 1.05, letters[p_idx], transform=ax.transAxes, fontsize=10.5, fontweight="bold", ha="right")
        ax.grid(axis="y", linestyle=":", alpha=0.35)
    axes[0].set_ylabel("Retrieval Accuracy Composite")
    if handles_lbls:
        fig.legend(*handles_lbls, loc="upper center", bbox_to_anchor=(0.52, 0.96), ncol=3, frameon=False, fontsize=7.6)
    fig.subplots_adjust(wspace=0.16, top=0.80, bottom=0.23, left=0.06, right=0.985)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot R2 MERFISH 295-Gene Panel Control Supplementary Figure.")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_r2_merfish_295_control.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "supp" / "supp_r2_merfish_295_control.pdf")
    args = parser.parse_args()
    print("Saved", plot_merfish_control(args.input, args.out))


if __name__ == "__main__":
    main()
