#!/usr/bin/env python3
"""Upstream aggregator for Supplementary Figures S18 & S19 (PBMC Top-K=100..300 Marker Metrics).

Reads raw per-cell Wilcoxon DEG outputs (``predicted_deg/``) across all 12 retrieval methods
and 9 PBMC-Ding query platforms (1,797 marker-eligible queries), adds a random-gene baseline,
and writes ``supp_s18_s19_pbmc_topk_metrics.csv`` (Recall, Precision, F1 at K=100..300).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from _marker_utils import MODELS_12_PBMC, load_pbmc_markers

K_TOP_GENES = [100, 150, 200, 250, 300]


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate Supplementary Figures S18 & S19 source CSV.")
    p.add_argument("--pbmc-h5ad", type=Path, required=True)
    p.add_argument("--pbmc-pred-deg-dir", type=Path, required=True)
    p.add_argument("--pbmc-marker-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(args.pbmc_h5ad, backed="r")
    ct_col = "CellType" if "CellType" in adata.obs.columns else "cell_type"
    cell_types = adata.obs[ct_col].astype(str).to_numpy()
    gene_universe = (
        adata.var["gene_name"].astype(str).str.upper().str.strip().unique()
        if "gene_name" in adata.var.columns
        else adata.var_names.astype(str).str.upper().str.strip().unique()
    )
    gt_markers = load_pbmc_markers(args.pbmc_marker_dir)
    rows: list[dict[str, object]] = []
    split_cells: dict[int, list[int]] = {}

    for raw_m, disp_m in MODELS_12_PBMC:
        for split in range(1, 10):
            de_dir = args.pbmc_pred_deg_dir / f"{raw_m}_{split}_method_l2_norm" / "de_tests"
            if not de_dir.is_dir():
                continue
            per_k: dict[int, list[tuple[float, float, float]]] = {K: [] for K in K_TOP_GENES}
            elig: list[int] = []
            for fp in sorted(de_dir.glob("*.csv")):
                if fp.stat().st_size == 0 or not fp.stem.isdigit():
                    continue
                cidx = int(fp.stem)
                if cidx >= len(cell_types) or cell_types[cidx] not in gt_markers:
                    continue
                df = pd.read_csv(fp, nrows=max(K_TOP_GENES))
                if "genes" not in df.columns or df.empty:
                    continue
                genes = df["genes"].dropna().astype(str).str.upper().str.strip().tolist()
                gt = gt_markers[cell_types[cidx]]
                elig.append(cidx)
                for K in K_TOP_GENES:
                    hit = len(set(genes[:K]) & gt)
                    rec, prec = hit / float(len(gt)), hit / float(K)
                    per_k[K].append((rec, prec, (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0))
            if raw_m == "uce":
                split_cells[split] = elig
            for K, vals in per_k.items():
                if vals:
                    rows.append({
                        "method": disp_m, "split": split, "k_genes": K,
                        "recall": float(np.mean([x[0] for x in vals])),
                        "precision": float(np.mean([x[1] for x in vals])),
                        "f1": float(np.mean([x[2] for x in vals])),
                        "n_queries": len(vals),
                    })

    rng = np.random.default_rng(42)
    for split, cidxs in sorted(split_cells.items()):
        for K in K_TOP_GENES:
            vals = []
            for cidx in cidxs:
                gt = gt_markers[cell_types[cidx]]
                hit = len(set(rng.choice(gene_universe, size=K, replace=False)) & gt)
                rec, prec = hit / float(len(gt)), hit / float(K)
                vals.append((rec, prec, (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0))
            if vals:
                rows.append({"method": "Random", "split": split, "k_genes": K, "recall": float(np.mean([x[0] for x in vals])), "precision": float(np.mean([x[1] for x in vals])), "f1": float(np.mean([x[2] for x in vals])), "n_queries": len(vals)})

    out_csv = args.output_dir / "supp_s18_s19_pbmc_topk_metrics.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
