#!/usr/bin/env python3
"""Aggregate raw Figure 3 DEG detection outputs into manuscript source CSVs.

Reproduces from raw per-cell differential expression tests (``predicted_deg/``) and
ground-truth marker annotations (``marker_annotations/``):
  - ``fig3bc_top100_recall.csv`` (Top-100 ground-truth marker recall across 9 PBMC splits)
  - ``fig3d_deg_overlap.csv`` (pairwise Jaccard similarity of Top-100 DEGs across 12 methods)
  - ``fig3d_marker_overlap.csv`` (pairwise Jaccard similarity of recovered ground-truth markers)

Usage:
    python scripts/aggregation/aggregate_fig3_deg.py \
        --pred-deg-dir /path/to/predicted_deg \
        --marker-dir /path/to/marker_annotations \
        --pbmc-h5ad data/PBMC-Ding/PBMC-Ding.h5ad \
        --output-dir results/source_data/fig3
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

METHODS = [
    ("uce", "UCE"),
    ("scimilarity", "SCimilarity"),
    ("scMulan", "scMuLan"),
    ("scgpt", "scGPT"),
    ("cellplm", "CellPLM"),
    ("scfoundation", "scFoundation"),
    ("geneformer", "Geneformer"),
    ("scvi", "scVI"),
    ("linearscvi", "LDVAE"),
    ("cellblast", "CellBlast"),
    ("cellfishing", "CellFishing.jl"),
    ("pca", "PCA"),
]

CONSISTENCY_ORDER = [
    "cellplm",
    "scMulan",
    "geneformer",
    "scgpt",
    "scimilarity",
    "uce",
    "scfoundation",
    "scvi",
    "linearscvi",
    "pca",
    "cellblast",
    "cellfishing",
]


def load_ground_truth_markers(marker_dir: Path) -> dict[str, set[str]]:
    gt: dict[str, set[str]] = {}
    for path in sorted(marker_dir.glob("*.csv")):
        ct = path.name.replace(" marker.csv", "").replace(".csv", "")
        if ct == "Nature killer cell":
            ct = "Natural killer cell"
        # Marker files are tab-separated exports (CellMarker / PanglaoDB) with gene symbols in column 2
        df = pd.read_csv(path, sep="\t")
        if df.shape[1] >= 3:
            genes = df.iloc[:, 2].dropna().astype(str)
        else:
            df = pd.read_csv(path)
            col = df.columns[1] if len(df.columns) > 1 and "Unnamed" in df.columns[0] else df.columns[0]
            genes = df[col].dropna().astype(str)
        gt[ct] = set(genes)
    return gt


def load_top_k_genes(pred_deg_dir: Path, method: str, split: int, top_k: int) -> dict[int, set[str]]:
    de_dir = pred_deg_dir / f"{method}_{split}_method_l2_norm" / "de_tests"
    if not de_dir.is_dir():
        return {}
    out: dict[int, set[str]] = {}
    for path in de_dir.glob("*.csv"):
        if path.stat().st_size == 0:
            continue
        try:
            cell_idx = int(path.stem)
        except ValueError:
            continue
        df = pd.read_csv(path, nrows=top_k)
        if "genes" in df.columns and len(df) > 0:
            out[cell_idx] = set(df["genes"].dropna().astype(str))
    return out


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = len(a | b)
    return float(len(a & b) / union) if union > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Figure 3 DEG benchmarks from raw DE tests.")
    parser.add_argument("--pred-deg-dir", type=Path, required=True, help="Directory with <method>_<split>_method_l2_norm/de_tests/")
    parser.add_argument("--marker-dir", type=Path, required=True, help="Directory with '<CellType> marker.csv' files")
    parser.add_argument("--pbmc-h5ad", type=Path, required=True, help="PBMC-Ding AnnData (.h5ad) with obs['CellType']")
    parser.add_argument("--top-k", type=int, default=100, help="Number of top DEGs evaluated (default: 100)")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for Figure 3 source CSVs")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    adata = ad.read_h5ad(args.pbmc_h5ad, backed="r")
    ct_col = "CellType" if "CellType" in adata.obs.columns else "cell_type"
    cell_types = adata.obs[ct_col].astype(str).to_numpy()
    gt_markers = load_ground_truth_markers(args.marker_dir)

    # 1. Top-K marker recall per method x 9 PBMC splits (Fig 3b/3c)
    recall_rows: list[dict[str, object]] = []
    cached_genes: dict[tuple[str, int], dict[int, set[str]]] = {}
    for raw_m, disp_m in METHODS:
        row: dict[str, object] = {"Unnamed: 0": disp_m}
        split_vals = []
        for split in range(1, 10):
            genes_by_cell = load_top_k_genes(args.pred_deg_dir, raw_m, split, args.top_k)
            cached_genes[(raw_m, split)] = genes_by_cell
            vals = []
            for cidx, gset in genes_by_cell.items():
                if cidx < len(cell_types):
                    ct = cell_types[cidx]
                    if ct in gt_markers and len(gt_markers[ct]) > 0:
                        vals.append(len(gset & gt_markers[ct]) / len(gt_markers[ct]))
            mean_val = float(np.mean(vals)) if vals else np.nan
            row[str(split - 1)] = mean_val
            if np.isfinite(mean_val):
                split_vals.append(mean_val)
        row["Row_Sum"] = float(np.sum(split_vals))
        recall_rows.append(row)

    recall_df = pd.DataFrame(recall_rows).sort_values("Row_Sum", ascending=False).reset_index(drop=True)
    recall_df.to_csv(args.output_dir / "fig3bc_top100_recall.csv")

    # 2. Pairwise Top-K DEG & recovered marker Jaccard consistency (Fig 3d)
    deg_mat = pd.DataFrame(0.0, index=CONSISTENCY_ORDER, columns=CONSISTENCY_ORDER)
    mk_mat = pd.DataFrame(0.0, index=CONSISTENCY_ORDER, columns=CONSISTENCY_ORDER)
    for i, m1 in enumerate(CONSISTENCY_ORDER):
        for j in range(i, len(CONSISTENCY_ORDER)):
            m2 = CONSISTENCY_ORDER[j]
            deg_j_splits, mk_j_splits = [], []
            for split in range(1, 10):
                g1 = cached_genes.get((m1, split), {})
                g2 = cached_genes.get((m2, split), {})
                common_cells = sorted(set(g1) & set(g2))
                if not common_cells:
                    continue
                deg_vals, mk_vals = [], []
                for cidx in common_cells:
                    deg_vals.append(jaccard(g1[cidx], g2[cidx]))
                    if cidx < len(cell_types) and cell_types[cidx] in gt_markers:
                        gt_set = gt_markers[cell_types[cidx]]
                        mk_vals.append(jaccard(g1[cidx] & gt_set, g2[cidx] & gt_set))
                if deg_vals:
                    deg_j_splits.append(float(np.mean(deg_vals)))
                if mk_vals:
                    mk_j_splits.append(float(np.mean(mk_vals)))
            dv = float(np.mean(deg_j_splits)) if deg_j_splits else np.nan
            mv = float(np.mean(mk_j_splits)) if mk_j_splits else np.nan
            deg_mat.loc[m1, m2] = deg_mat.loc[m2, m1] = dv
            mk_mat.loc[m1, m2] = mk_mat.loc[m2, m1] = mv

    deg_mat.to_csv(args.output_dir / "fig3d_deg_overlap.csv")
    mk_mat.to_csv(args.output_dir / "fig3d_marker_overlap.csv")

    # 3. Split-1 per-cell-type Top-K DEG detection frequency tables (Fig 3e)
    freq_dir = args.output_dir / "frequency"
    freq_dir.mkdir(parents=True, exist_ok=True)
    split1_cells = sorted(set().union(*[cached_genes.get((m, 1), {}).keys() for m in CONSISTENCY_ORDER]))
    for ct in sorted({cell_types[c] for c in split1_cells if c < len(cell_types)}):
        ct_cells = [c for c in split1_cells if c < len(cell_types) and cell_types[c] == ct]
        if not ct_cells:
            continue
        m_counts: dict[str, dict[str, int]] = {}
        all_g: set[str] = set()
        for m in CONSISTENCY_ORDER:
            counts: dict[str, int] = {}
            gmap = cached_genes.get((m, 1), {})
            for c in ct_cells:
                for g in gmap.get(c, ()):
                    counts[g] = counts.get(g, 0) + 1
                    all_g.add(g)
            m_counts[m] = counts
        sorted_g = sorted(all_g)
        fdf = pd.DataFrame({"genes": sorted_g, **{m: [m_counts[m].get(g, 0) for g in sorted_g] for m in CONSISTENCY_ORDER}})
        fdf.to_csv(freq_dir / f"{ct}.csv")
    print(f"Wrote Figure 3 aggregated CSVs (3b/3c/3d + 3e frequency/) to {args.output_dir}")


if __name__ == "__main__":
    main()
