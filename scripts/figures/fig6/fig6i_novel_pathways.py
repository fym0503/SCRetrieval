#!/usr/bin/env python3
"""Reproduce Main Figure 6i: Novel Group vs. Other enriched pathways dot plot.

Reads ``results/source_data/fig6/fig6i_hypergeometric_scimilarity.csv`` (hypergeometric
pathway enrichment of ADHC1 low-similarity DEGs) and plots ``-log10(p-value)`` across
the curated AD-relevant immune, myeloid, microglia, oligodendrocyte, amyloid, and p38
MAPK pathways matching Manuscript Figure 6i.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _style import DEFAULT_OUT_DIR, NAVY, SOURCE_DATA_DIR, apply_nature_style, save_figure

CURATED_PATHWAYS = [
    ("GOBP_REGULATION_OF_IMMUNE_SYSTEM_PROCESS", "Reg. Immune Process"),
    ("GOBP_POSITIVE_REGULATION_OF_IMMUNE_RESPONSE", "Reg. Immune Response"),
    ("GOBP_ACTIVATION_OF_IMMUNE_RESPONSE", "Act. Immune Response"),
    ("GOBP_REGULATION_OF_MYELOID_CELL_DIFFERENTIATION", "Reg. Myeloid Diff."),
    ("GOBP_MYELOID_CELL_DIFFERENTIATION", "Myeloid Diff."),
    ("GOBP_MYELOID_CELL_HOMEOSTASIS", "Myeloid Homeostasis"),
    ("HU_FETAL_RETINA_MICROGLIA", "Retinal Microglia"),
    ("ZHONG_PFC_MAJOR_TYPES_MICROGLIA", "PFC Microglia"),
    ("DESCARTES_FETAL_CEREBELLUM_OLIGODENDROCYTES", "Cere. Oligo."),
    ("CAHOY_OLIGODENDROCUTIC", "Oligodendrocytic"),
    ("LEIN_OLIGODENDROCYTE_MARKERS", "Oligo. Markers"),
    ("GOMF_AMYLOID_BETA_BINDING", "Amyloid Beta Binding"),
    ("GOBP_REGULATION_OF_AMYLOID_FIBRIL_FORMATION", "Amyloid fibril formation"),
    ("GOBP_P38MAPK_CASCADE", "P38 MAPK Cascade"),
]


def plot_fig6i(input_csv: Path, out_path: Path) -> Path:
    apply_nature_style(base_font=8.0)
    df = pd.read_csv(input_csv)
    lookup = df.set_index("Pathway")["pval"].to_dict()

    labels, vals = [], []
    for raw_name, short_label in CURATED_PATHWAYS:
        if raw_name in lookup:
            labels.append(short_label)
            vals.append(float(-np.log10(max(float(lookup[raw_name]), 1e-300))))

    fig, ax = plt.subplots(figsize=(3.9, 3.6), dpi=300)
    y = np.arange(len(labels))
    ax.scatter(vals, y, marker="x", s=26, linewidths=1.35, color=NAVY, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(1.0, 5.0)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xlabel("-log p-value", fontsize=8.6)
    ax.set_title("Novel Group v.s. Other", fontsize=9.0, pad=5)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.1)
        ax.spines[sp].set_color("#000000")
    ax.tick_params(direction="out", width=1.0, length=4.0, colors="#000000")

    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Main Figure 6i (ADHC1 novel-group enriched pathways).")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "fig6" / "fig6i_hypergeometric_scimilarity.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR / "fig6" / "fig6i_novel_pathways.pdf")
    args = parser.parse_args()
    saved = plot_fig6i(args.input, args.out)
    print(f"Saved {saved}")


if __name__ == "__main__":
    main()
