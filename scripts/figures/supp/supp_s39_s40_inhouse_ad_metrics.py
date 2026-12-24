#!/usr/bin/env python3
"""Reproduce Supplementary Figures S39 and S40: In-house AD scRNA-seq and ST full metrics.

Reads ``results/source_data/supp/supp_s39_inhouse_sc_full_metrics.csv`` and
``results/source_data/supp/supp_s40_inhouse_st_full_metrics.csv`` (R1-corrected metrics +
post-fix CellFishing.jl with sorted CSR indices and ENSG-to-HGNC symbol alignment) and
renders Accuracy, Diversity, and Fairness panels for both Cell Type and Cell Type + Condition.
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

PANELS = [
    ("accuracy_composite", "Retrieval Accuracy", "#2B5B84"),
    ("diversity_composite", "Retrieval Diversity", "#2D8A68"),
    ("fairness_composite", "Retrieval Fairness", "#C46D28"),
]


def plot_inhouse_supp(csv_path: Path, fig_num: str, modality: str, out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    df = pd.read_csv(csv_path)
    modes = [("celltype", "Cell Type Only"), ("celltype_disease", "Cell Type + Condition")]
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), dpi=300)

    for r, (mode_key, mode_title) in enumerate(modes):
        sub = df[df["mode"] == mode_key].copy()
        for c, (col, title, color) in enumerate(PANELS):
            ax = axes[r, c]
            s = sub.sort_values(col, ascending=True).reset_index(drop=True)
            y = np.arange(len(s))
            vals = s[col].to_numpy(dtype=float)
            ax.barh(y, vals, color=color, alpha=0.82, edgecolor="#1F2933", linewidth=0.4)
            for yi, v in zip(y, vals):
                ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=6.0)
            ax.set_yticks(y)
            ax.set_yticklabels(s["method"], fontsize=6.8)
            ax.set_xlim(0, 1.05)
            ax.grid(axis="x", linestyle=":", alpha=0.35)
            ax.set_title(f"{mode_title} — {title}", fontsize=8.0, fontweight="bold")

    fig.suptitle(f"Supplementary Figure {fig_num}: In-House AD {modality} Benchmark (R1-Corrected + CellFishing.jl Fix)", fontsize=9.8, fontweight="bold", y=0.98)
    fig.subplots_adjust(wspace=0.40, hspace=0.34, top=0.90, bottom=0.07, left=0.11, right=0.98)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figures S39 and S40.")
    parser.add_argument("--s39-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s39_inhouse_sc_full_metrics.csv")
    parser.add_argument("--s40-csv", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s40_inhouse_st_full_metrics.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR / "supp")
    args = parser.parse_args()
    if args.s39_csv.exists():
        print("Saved", plot_inhouse_supp(args.s39_csv, "39", "scRNA-seq", args.out_dir / "supp_s39_inhouse_sc_metrics.pdf"))
    if args.s40_csv.exists():
        print("Saved", plot_inhouse_supp(args.s40_csv, "40", "Spatial Transcriptomics (ST)", args.out_dir / "supp_s40_inhouse_st_metrics.pdf"))


if __name__ == "__main__":
    main()
