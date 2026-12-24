#!/usr/bin/env python3
"""Reproduce Main Figure 3e: DEG detection proportion (Top-3 FMs vs VAE-based TMs).

Reads per-cell-type DEG detection count tables (``{cell_type}.csv`` produced by
``downstream_analysis/deg_detection/Panel_benchmark_marker_detection_accuracy/DE_genes_plots.ipynb``)
and plots the horizontal grouped bar chart (mean + SD across SCimilarity, scMuLan, UCE vs.
scVI, LDVAE, CellBlast) for the 8 highlighted marker genes across 4 PBMC cell types.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import BEIGE, DEFAULT_OUT_DIR, NAVY, SOURCE_DATA_DIR, apply_nature_style, save_figure

# Exact PBMC query counts per cell type in platform-1 benchmark (from DE_genes_plots.ipynb)
DEFAULT_CT_COUNTS = {
    "Cytotoxic T cell": 40,
    "Natural killer cell": 15,
    "CD14+ monocyte": 24,
    "B cell": 49,
}

CELLTYPE_SPECS = [
    ("Cytotoxic T cell", "Cytotoxic T", ["KLRB1", "TRGC2"]),
    ("Natural killer cell", "NK cells", ["MYOM2", "IGFBP7"]),
    ("CD14+ monocyte", "CD14+\nmonocyte", ["CD68", "MPEG1"]),
    ("B cell", "B cells", ["BTG1", "RPL22"]),
]

TOP3_FMS = ["scimilarity", "scMulan", "uce"]
VAE_TMS = ["scvi", "linearscvi", "cellblast"]


def plot_fig3e(freq_dir: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    if not freq_dir.exists():
        raise FileNotFoundError(
            f"DEG frequency directory not found: {freq_dir}\n"
            "Generate per-cell-type frequency CSVs via "
            "downstream_analysis/deg_detection/Panel_benchmark_marker_detection_accuracy/DE_genes_plots.ipynb "
            "from PBMC benchmark outputs, then re-run with --freq-dir <dir>."
        )

    fig, axes = plt.subplots(len(CELLTYPE_SPECS), 1, figsize=(4.2, 5.2), dpi=300, sharex=True)
    for ax_i, (ct_key, ct_label, genes) in enumerate(CELLTYPE_SPECS):
        ax = axes[ax_i]
        csv_path = freq_dir / f"{ct_key}.csv"
        if not csv_path.exists():
            csv_path = freq_dir / f"{ct_key}_prior.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing cell-type DEG frequency table: {csv_path}")

        df = pd.read_csv(csv_path)
        if "genes" not in df.columns:
            df = df.rename(columns={df.columns[1]: "genes"})
        df = df.set_index("genes")
        denom = float(DEFAULT_CT_COUNTS[ct_key])

        y = np.arange(len(genes))
        bar_h = 0.34
        fm_means, fm_sds, tm_means, tm_sds = [], [], [], []
        for g in genes:
            fm_vals = np.array([float(df.loc[g, m]) / denom if g in df.index else 0.0 for m in TOP3_FMS])
            tm_vals = np.array([float(df.loc[g, m]) / denom if g in df.index else 0.0 for m in VAE_TMS])
            fm_means.append(float(fm_vals.mean()))
            fm_sds.append(float(fm_vals.std(ddof=1)))
            tm_means.append(float(tm_vals.mean()))
            tm_sds.append(float(tm_vals.std(ddof=1)))

        ax.barh(y - bar_h / 2, fm_means, height=bar_h, color=NAVY, edgecolor="#222222", lw=0.5, label="Top-3 FMs")
        ax.barh(y + bar_h / 2, tm_means, height=bar_h, color=BEIGE, edgecolor="#222222", lw=0.5, label="VAE-based TMs")
        ax.errorbar(fm_means, y - bar_h / 2, xerr=[np.zeros(len(genes)), fm_sds], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=2.2)
        ax.errorbar(tm_means, y + bar_h / 2, xerr=[np.zeros(len(genes)), tm_sds], fmt="none", ecolor="#222222", elinewidth=0.75, capsize=2.2)

        ax.set_yticks(y)
        ax.set_yticklabels(genes, fontstyle="italic", fontsize=8.2)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.05)
        ax.set_ylabel(ct_label, fontsize=8.0, labelpad=6)
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        ax.spines["top"].set_linewidth(0.55)
        ax.spines["right"].set_linewidth(0.55)

    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.48), ncol=2, frameon=False, fontsize=8.0)
    axes[-1].set_xlabel("Cells with detected DEG / All cells", fontsize=8.5)
    fig.tight_layout(h_pad=0.35)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 3e (DEG detection proportion bars).")
    parser.add_argument(
        "--freq-dir",
        type=Path,
        default=SOURCE_DATA_DIR / "fig3" / "frequency",
        help="Directory containing per-cell-type DEG count CSVs (default: bundled results/source_data/fig3/frequency).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR / "fig3" / "fig3e_deg_proportions.pdf",
    )
    args = parser.parse_args()
    saved = plot_fig3e(args.freq_dir, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
