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

    # Unified clean open-axis horizontal bar chart matching Manuscript Figure 3e
    fig, ax = plt.subplots(figsize=(4.4, 5.2), dpi=300)
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42

    y_pos = []
    gene_labels = []
    fm_means, fm_sds, tm_means, tm_sds = [], [], [], []
    ct_spans = []
    cur_y = 0.0

    for ct_key, ct_label, genes in CELLTYPE_SPECS:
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

        start_y = cur_y
        for g in genes:
            fm_vals = np.array([float(df.loc[g, m]) / denom if g in df.index else 0.0 for m in TOP3_FMS])
            tm_vals = np.array([float(df.loc[g, m]) / denom if g in df.index else 0.0 for m in VAE_TMS])
            y_pos.append(cur_y)
            gene_labels.append(g)
            fm_means.append(float(fm_vals.mean()))
            fm_sds.append(float(fm_vals.std(ddof=1)))
            tm_means.append(float(tm_vals.mean()))
            tm_sds.append(float(tm_vals.std(ddof=1)))
            cur_y += 1.0
        ct_spans.append((ct_label, start_y, cur_y - 1.0))
        cur_y += 0.45

    y_arr = np.array(y_pos, dtype=float)
    bar_h = 0.36
    ax.barh(y_arr - bar_h / 2, fm_means, height=bar_h, color="#1B5785", edgecolor="#000000", lw=0.6, label="Top-3 FMs")
    ax.barh(y_arr + bar_h / 2, tm_means, height=bar_h, color="#DCD7CD", edgecolor="#000000", lw=0.6, label="VAE-based TMs")
    ax.errorbar(fm_means, y_arr - bar_h / 2, xerr=[np.zeros(len(y_arr)), fm_sds], fmt="none", ecolor="#000000", elinewidth=0.85, capsize=2.4)
    ax.errorbar(tm_means, y_arr + bar_h / 2, xerr=[np.zeros(len(y_arr)), tm_sds], fmt="none", ecolor="#000000", elinewidth=0.85, capsize=2.4)

    ax.set_yticks(y_arr)
    ax.set_yticklabels(gene_labels, fontsize=8.4, color="#000000")
    ax.set_ylim(cur_y - 0.85, -0.65)
    ax.set_xlim(0.0, 1.05)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Cells with detected DEG / All cells", fontsize=8.8, color="#000000")
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.1)
        ax.spines[sp].set_color("#000000")
    ax.tick_params(direction="out", width=1.0, length=4.0, colors="#000000")

    # Left vertical cell-type group annotations matching Manuscript Fig 3e
    for ct_label, y0, y1 in ct_spans:
        ymid = 0.5 * (y0 + y1)
        ax.text(-0.27, ymid, ct_label, transform=ax.get_yaxis_transform(), ha="center", va="center", rotation=90, fontsize=8.4, color="#000000")

    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.09), ncol=2, frameon=False, fontsize=8.4)
    fig.subplots_adjust(left=0.28, right=0.97, top=0.90, bottom=0.11)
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
