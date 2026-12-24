#!/usr/bin/env python3
"""Aggregate per-cell-type retrieval accuracy into Figure 5a, 5b, S30, and S31 tables.

Consumes a unified per-cell-type metric table (all 7 datasets x cell types x 12 methods,
using R2 post-fix traditional-method retrieval results and R1-corrected nDCG) and emits:
  - ``fig5a_abundance_map_corr.csv`` & ``fig5a_abundance_ndcg_corr.csv``
  - ``fig5b_abundance_tertiles_map.csv`` & ``fig5b_abundance_tertiles_ndcg.csv``
  - ``supp_s30_abundance_5metrics_corr.csv`` (MAP, VoteAcc, AvgAcc, nDCG, MRR)
  - ``supp_s31_abundance_5metrics_tertiles.csv`` (full non-bootstrapped tertile table)

Usage:
    python scripts/aggregation/aggregate_fig5_rarity.py \
        --celltype-metrics results/source_data/supp/all_celltype_metrics_postfix.csv \
        --fig5-out-dir results/source_data/fig5 \
        --supp-out-dir results/source_data/supp
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

FOUNDATION = {"scgpt", "scfoundation", "scimilarity", "geneformer", "scmulan", "cellplm", "uce"}
TRADITIONAL = {"scvi", "cellfishing", "linearscvi", "pca", "cellblast"}
DISPLAY_NAME = {
    "scgpt": "scGPT",
    "scfoundation": "scFoundation",
    "scimilarity": "SCimilarity",
    "geneformer": "Geneformer",
    "scmulan": "scMuLan",
    "cellplm": "CellPLM",
    "uce": "UCE",
    "scvi": "scVI",
    "cellfishing": "CellFishing.jl",
    "linearscvi": "LDVAE",
    "pca": "PCA",
    "cellblast": "CellBlast",
}
METRICS = ["MAP", "Vote Acc", "Avg Acc", "nDCG", "MRR"]


def assign_tertiles(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ct_counts = out[["dataset", "cell_type", "cell_count"]].drop_duplicates().copy()
    cat_map: dict[tuple[str, str], str] = {}
    rank_map: dict[tuple[str, str], float] = {}
    for ds, grp in ct_counts.groupby("dataset"):
        grp_s = grp.sort_values("cell_count", ascending=True).reset_index(drop=True)
        n = len(grp_s)
        for idx, row in grp_s.iterrows():
            key = (str(ds), str(row["cell_type"]))
            rank_map[key] = float(idx + 1)
            if n == 1:
                cat = "Medium"
            elif n == 2:
                cat = "Rare" if idx == 0 else "Abundant"
            else:
                cat = ["Rare", "Medium", "Abundant"][min(2, int(idx * 3 / n))]
            cat_map[key] = cat
    out["abundance_rank"] = [rank_map[(d, c)] for d, c in zip(out["dataset"], out["cell_type"])]
    out["abundance_category"] = [cat_map[(d, c)] for d, c in zip(out["dataset"], out["cell_type"])]
    out["model_norm"] = out["model"].astype(str).str.lower()
    out["model_group"] = np.where(out["model_norm"].isin(FOUNDATION), "FM", "TM")
    out["model_display"] = out["model_norm"].map(lambda m: DISPLAY_NAME.get(m, m))
    return out


def compute_corr_wide(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for (ds, disp), grp in df.groupby(["dataset", "model_display"]):
        x = grp["abundance_rank"].to_numpy(dtype=float)
        y = grp[metric].to_numpy(dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        x, y = x[valid], y[valid]
        if len(x) < 3:
            continue
        if np.std(y) < 1e-12:
            r = 0.0
        else:
            r = float(pearsonr(x, y)[0])
        records.append({"dataset": ds, "method": disp, "r": r})
    long_df = pd.DataFrame(records)
    wide = long_df.pivot(index="dataset", columns="method", values="r")
    order = wide.median(axis=0).sort_values(ascending=True).index.tolist()
    return wide[order]


def build_tertile_panel(df: pd.DataFrame, metric: str, n_per_group: int = 100, seed: int = 42) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(seed)
    for cat in ["Rare", "Medium", "Abundant"]:
        sub = df[df["abundance_category"] == cat]
        for grp_name in ["TM", "FM"]:
            vals = sub[sub["model_group"] == grp_name][metric].dropna().to_numpy(dtype=float)
            sampled = rng.choice(vals, size=n_per_group, replace=True)
            for v in sampled:
                rows.append({"abundance": cat, "model_group": grp_name, metric: float(v)})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate per-cell-type metrics into Fig 5a/5b and S30/S31 CSVs.")
    parser.add_argument("--celltype-metrics", type=Path, required=True, help="Long per-cell-type CSV with MAP/Vote Acc/Avg Acc/nDCG/MRR")
    parser.add_argument("--fig5-out-dir", type=Path, required=True, help="Output dir for Fig 5a/5b CSVs")
    parser.add_argument("--supp-out-dir", type=Path, required=True, help="Output dir for S30/S31 CSVs")
    args = parser.parse_args()

    args.fig5_out_dir.mkdir(parents=True, exist_ok=True)
    args.supp_out_dir.mkdir(parents=True, exist_ok=True)

    df = assign_tertiles(pd.read_csv(args.celltype_metrics))

    # Fig 5a (MAP + R1-corrected nDCG)
    corr_map = compute_corr_wide(df, "MAP")
    corr_ndcg = compute_corr_wide(df, "nDCG")
    corr_map.to_csv(args.fig5_out_dir / "fig5a_abundance_map_corr.csv")
    corr_ndcg.to_csv(args.fig5_out_dir / "fig5a_abundance_ndcg_corr.csv")

    # Fig 5b (full exact per-cell-type table with cell_count and tertile labels)
    t_map = df[["dataset", "cell_type", "cell_count", "model_display", "abundance_category", "model_group", "MAP"]].rename(
        columns={"abundance_category": "abundance"}
    )
    t_ndcg = df[["dataset", "cell_type", "cell_count", "model_display", "abundance_category", "model_group", "nDCG"]].rename(
        columns={"abundance_category": "abundance"}
    )
    t_map.to_csv(args.fig5_out_dir / "fig5b_abundance_tertiles_map.csv", index=False)
    t_ndcg.to_csv(args.fig5_out_dir / "fig5b_abundance_tertiles_ndcg.csv", index=False)

    # S30: all 5 metrics abundance correlation (long form)
    s30_rows = []
    for metric in METRICS:
        w = compute_corr_wide(df, metric)
        m_long = w.reset_index().melt(id_vars="dataset", var_name="method", value_name="pearson_r")
        m_long["metric"] = metric
        s30_rows.append(m_long)
    pd.concat(s30_rows, ignore_index=True).to_csv(args.supp_out_dir / "supp_s30_abundance_5metrics_corr.csv", index=False)

    # S31: full per-cell-type tertile table across all 5 metrics
    df[["dataset", "cell_type", "cell_count", "abundance_category", "model_display", "model_group"] + METRICS].to_csv(
        args.supp_out_dir / "supp_s31_abundance_5metrics_tertiles.csv", index=False
    )
    print(f"Wrote Fig 5a/5b to {args.fig5_out_dir} and S30/S31 to {args.supp_out_dir}")


if __name__ == "__main__":
    main()
