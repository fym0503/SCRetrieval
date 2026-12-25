#!/usr/bin/env python3
"""Aggregate raw Figure 4 novel cell type detection similarity arrays into source CSVs.

Reads the raw ``result_base/`` outputs (seen/unseen cosine similarity `.npy` arrays for
PBMC, Pancreas, COVID-19, and Ionocyte), computes Top-1 similarity AUROC per unit and
experiment, runs two-sided paired Wilcoxon signed-rank tests, and writes all CSVs used by
``scripts/figures/fig4/fig4c_auroc_benchmarks.py`` and ``fig4d_wilcoxon_heatmap.py``.

Usage:
    python scripts/aggregation/aggregate_fig4_novel.py \
        --result-base-dir /path/to/result_base \
        --output-dir results/source_data/fig4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

MODEL_MAP = {
    "scimilarity": "SCimilarity",
    "scgpt": "scGPT",
    "scfoundation": "scFoundation",
    "scMulan": "scMuLan",
    "scmulan": "scMuLan",
    "cellplm": "CellPLM",
    "uce": "UCE",
    "geneformer": "Geneformer",
    "scvi": "scVI",
    "cellblast": "CellBlast",
    "linearscvi": "LDVAE",
    "cellfishing": "CellFishing.jl",
    "pca": "PCA",
}


def top1_auroc(seen_sim: np.ndarray, unseen_sim: np.ndarray, is_distance: bool = False) -> float:
    s1 = seen_sim[:, 0] if seen_sim.ndim == 2 else seen_sim
    u1 = unseen_sim[:, 0] if unseen_sim.ndim == 2 else unseen_sim
    s1 = np.asarray(s1, dtype=np.float64)
    u1 = np.asarray(u1, dtype=np.float64)
    if is_distance:
        # CellFishing.jl outputs native LSH distances (smaller = more similar).
        # Invert positive distances to similarity polarity before AUROC.
        s1 = 1.0 / np.maximum(s1, 1e-12)
        u1 = 1.0 / np.maximum(u1, 1e-12)
    y = np.concatenate([np.ones(len(u1), dtype=np.int32), np.zeros(len(s1), dtype=np.int32)])
    scores = np.concatenate([-u1, -s1])
    return float(roc_auc_score(y, scores))


def collect_seen_unseen_folder(folder: Path) -> pd.DataFrame:
    rows: dict[str, dict[str, float]] = {}
    for sub in sorted(folder.iterdir()):
        if not sub.is_dir():
            continue
        parts = sub.name.split("_", 2)
        if len(parts) < 3:
            continue
        raw_m, split_id, cell_type = parts
        model = MODEL_MAP.get(raw_m)
        if model is None:
            continue
        sp = sub / "seen_cosine_similarity.npy"
        up = sub / "unseen_cosine_similarity.npy"
        if not (sp.exists() and up.exists()):
            continue
        sn = np.load(sp)
        un = np.load(up)
        if len(sn) == 0 or len(un) == 0:
            continue
        rows.setdefault(f"{cell_type} | {split_id}", {})[model] = top1_auroc(
            sn, un, is_distance=(model == "CellFishing.jl")
        )
    df = pd.DataFrame.from_dict(rows, orient="index").dropna()
    df.index.name = "experiment"
    order = df.mean(axis=0).sort_values(ascending=False).index.tolist()
    return df[order]


def build_wilcoxon_matrices(paired_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = list(paired_df.columns)
    pmat = pd.DataFrame(1.0, index=models, columns=models)
    smat = pd.DataFrame("−", index=models, columns=models)
    for i, m1 in enumerate(models):
        smat.loc[m1, m1] = "1.0"
        for j, m2 in enumerate(models):
            if i == j:
                continue
            a = paired_df[m1].to_numpy(dtype=float)
            b = paired_df[m2].to_numpy(dtype=float)
            diff = a - b
            if np.allclose(diff, 0.0):
                pval = 1.0
            else:
                _, pval = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
            pmat.loc[m1, m2] = float(pval)
            if pval < 0.01:
                star = "**"
            elif pval < 0.05:
                star = "*"
            else:
                star = ""
            if star:
                if i < j:
                    arrow = "→" if np.median(a) >= np.median(b) else "←"
                else:
                    arrow = "↑" if np.median(b) >= np.median(a) else "↓"
                smat.loc[m1, m2] = f"{star}{arrow}"
    pmat.index.name = "model"
    smat.index.name = "model"
    return pmat, smat


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Figure 4 novel cell-type AUROCs from raw similarity arrays.")
    parser.add_argument("--result-base-dir", type=Path, required=True, help="Path to result_base/ containing PBMC/Pancreas/COVID/Ionocyte folders")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for Figure 4 source CSVs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    pbmc_dir = args.result_base_dir / "model_seen_unseen_result"
    if pbmc_dir.is_dir():
        pbmc_paired = collect_seen_unseen_folder(pbmc_dir)
        pbmc_paired.to_csv(args.output_dir / "fig4d_PBMC_paired_input.csv")
        pmat, smat = build_wilcoxon_matrices(pbmc_paired)
        pmat.to_csv(args.output_dir / "fig4d_PBMC_p_raw_matrix.csv")
        smat.to_csv(args.output_dir / "fig4d_PBMC_symbols_matrix.csv")
        # Aggregate per cell type for Fig 4c
        pbmc_ct = pbmc_paired.copy()
        pbmc_ct["unit"] = [idx.split(" | ")[0] for idx in pbmc_ct.index]
        pbmc_unit = pbmc_ct.groupby("unit").mean()
        pbmc_unit = pbmc_unit[pbmc_unit.mean().sort_values(ascending=True).index]
        pbmc_unit.to_csv(args.output_dir / "fig4c_PBMC_auroc.csv")
        print(f"Wrote PBMC paired ({pbmc_paired.shape}) and unit ({pbmc_unit.shape}) tables")

    pan_dir = args.result_base_dir / "novel_discovery_pancreas"
    if pan_dir.is_dir():
        pan_paired = collect_seen_unseen_folder(pan_dir)
        pan_paired.to_csv(args.output_dir / "fig4d_Pancreas_paired_input.csv")
        pmat, smat = build_wilcoxon_matrices(pan_paired)
        pmat.to_csv(args.output_dir / "fig4d_Pancreas_p_raw_matrix.csv")
        smat.to_csv(args.output_dir / "fig4d_Pancreas_symbols_matrix.csv")
        pan_ct = pan_paired.copy()
        pan_ct["unit"] = [idx.split(" | ")[0] for idx in pan_ct.index]
        pan_unit = pan_ct.groupby("unit").mean()
        pan_unit = pan_unit[pan_unit.mean().sort_values(ascending=True).index]
        pan_unit.to_csv(args.output_dir / "fig4c_Pancreas_auroc.csv")
        print(f"Wrote Pancreas paired ({pan_paired.shape}) and unit ({pan_unit.shape}) tables")


if __name__ == "__main__":
    main()
