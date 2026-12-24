#!/usr/bin/env python3
"""Reproduce Supplementary Figures S1, S2, and S3 (all 21 metrics across all 8 benchmarks).

Reads ``results/source_data/supp/supp_s01_s03_all21_metrics_postfix.csv`` (8 datasets x
12 methods x 21 metrics, incorporating R1 metric fixes and all 16 R2 Major Comment #2
traditional-method bug fixes) and renders publication-grade dot-matrix panels for:
  - S1: Cross-platform (PBMC-Ding, Pancreas)
  - S2: Cross-species (Tabula, Cerebellum-dev, Muscle-Aging)
  - S3: Cross-technology (Arterial-Aorta, Arterial-RCA, Limb-Embryo)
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

SCENARIOS = {
    "S1": ("Cross-Platform (PBMC-Ding, Pancreas)", ["PBMC-Ding", "Pancreas"]),
    "S2": ("Cross-Species (Tabula, Cerebellum-dev, Muscle-Aging)", ["Tabula", "Cerebellum-dev", "Muscle-Aging"]),
    "S3": ("Cross-Technology (Arterial-Aorta, Arterial-RCA, Limb-Embryo)", ["Arterial-Aorta", "Arterial-RCA", "Limb-Embryo"]),
}

METRIC_GROUPS = [
    ("Accuracy", ["Top-K Vote Accuracy", "Top-K Average Accuracy", "Mean Average Precision (MAP)", "Normalized Discounted Cumulative Gain (nDCG)", "Mean Reciprocal Rank (MRR)"], "#2B5B84"),
    ("Diversity", ["Average Entropy", "Average α-NDCG"], "#2D8A68"),
    (
        "Fairness (1 − Gini)",
        [
            "Top-K Vote Accuracy_gini", "Top-K Vote Accuracy_celltype_gini",
            "Top-K Average Accuracy_gini", "Top-K Average Accuracy_celltype_gini",
            "MAP_gini", "MAP_celltype_gini",
            "nDCG_gini", "nDCG_celltype_gini",
            "MRR_gini", "MRR_celltype_gini",
            "Entropy_gini", "Entropy_cell_type_gini",
            "α-NDCG_gini", "α-NDCG_cell_type_gini",
        ],
        "#C46D28",
    ),
]

SHORT_LABEL = {
    "Top-K Vote Accuracy": "VoteAcc",
    "Top-K Average Accuracy": "AvgAcc",
    "Mean Average Precision (MAP)": "MAP",
    "Normalized Discounted Cumulative Gain (nDCG)": "nDCG",
    "Mean Reciprocal Rank (MRR)": "MRR",
    "Average Entropy": "Norm. Entropy",
    "Average α-NDCG": "α-NDCG",
    "Top-K Vote Accuracy_gini": "1 − Gini(Vote)",
    "Top-K Vote Accuracy_celltype_gini": "1 − CT-Gini(Vote)",
    "Top-K Average Accuracy_gini": "1 − Gini(Avg)",
    "Top-K Average Accuracy_celltype_gini": "1 − CT-Gini(Avg)",
    "MAP_gini": "1 − Gini(MAP)",
    "MAP_celltype_gini": "1 − CT-Gini(MAP)",
    "nDCG_gini": "1 − Gini(nDCG)",
    "nDCG_celltype_gini": "1 − CT-Gini(nDCG)",
    "MRR_gini": "1 − Gini(MRR)",
    "MRR_celltype_gini": "1 − CT-Gini(MRR)",
    "Entropy_gini": "1 − Gini(Ent)",
    "Entropy_cell_type_gini": "1 − CT-Gini(Ent)",
    "α-NDCG_gini": "1 − Gini(α-NDCG)",
    "α-NDCG_cell_type_gini": "1 − CT-Gini(α-NDCG)",
}


def plot_scenario(df: pd.DataFrame, key: str, title: str, datasets: list[str], out_path: Path) -> Path:
    apply_nature_style(base_font=7.5)
    metric_cols = [m for _, ms, _ in METRIC_GROUPS for m in ms if m in df.columns]
    n_ds = len(datasets)
    fig, axes = plt.subplots(1, n_ds, figsize=(4.6 * n_ds + 1.2, 5.4), dpi=300, sharey=True)
    if n_ds == 1:
        axes = [axes]

    for ax, ds in zip(axes, datasets):
        sub = df[df["dataset"] == ds].copy()
        if sub.empty:
            continue
        acc_cols = [m for m in METRIC_GROUPS[0][1] if m in sub.columns]
        sub["_sort"] = sub[acc_cols].mean(axis=1)
        sub = sub.sort_values("_sort", ascending=False).reset_index(drop=True)
        methods = sub["method"].tolist()

        mat = np.zeros((len(metric_cols), len(methods)), dtype=float)
        for r, m in enumerate(metric_cols):
            vals = sub[m].to_numpy(dtype=float)
            if "gini" in m.lower():
                vals = 1.0 - vals
            mat[r, :] = np.clip(vals, 0.0, 1.0)

        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=1.0)
        for r in range(mat.shape[0]):
            for c in range(mat.shape[1]):
                v = mat[r, c]
                if np.isfinite(v):
                    ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5.3, color="white" if v > 0.62 else "#1F2933")

        # Group separators
        ax.axhline(4.5, color="#FFFFFF", linewidth=1.6)
        ax.axhline(6.5, color="#FFFFFF", linewidth=1.6)

        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=42, ha="right", fontsize=6.8)
        ax.set_title(ds, fontsize=9.0, fontweight="bold", pad=6)

    axes[0].set_yticks(range(len(metric_cols)))
    axes[0].set_yticklabels([SHORT_LABEL.get(m, m) for m in metric_cols], fontsize=6.8)

    fig.suptitle(f"Supplementary Figure {key[1:]}: {title} (R2 Post-Fix)", fontsize=10.0, fontweight="bold", y=0.99)
    fig.subplots_adjust(wspace=0.08, top=0.90, bottom=0.22, left=0.14, right=0.90)
    cax = fig.add_axes([0.915, 0.22, 0.015, 0.68])
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Score (higher = better)", fontsize=7.5)
    return save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Supplementary Figures S1, S2, and S3.")
    parser.add_argument("--input", type=Path, default=SOURCE_DATA_DIR / "supp" / "supp_s01_s03_all21_metrics_postfix.csv")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR / "supp")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    for key, (title, datasets) in SCENARIOS.items():
        out = plot_scenario(df, key, title, datasets, args.out_dir / f"supp_{key.lower()}_all_metrics.pdf")
        print(f"Saved {out}")


if __name__ == "__main__":
    main()
