#!/usr/bin/env python3
"""
Convert CellFishing.jl neighbors_index_100.tsv into standard SCRetrieval output CSVs
(cell_type.csv / batch.csv / assay.csv / reference_obs.csv) consumed directly by
quantitative_metrics/calulate_metrics_*.py.
"""
import argparse
import os
import anndata as ad
import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Export CellFishing.jl TSV neighbors to SCRetrieval CSV format.")
    p.add_argument("--neighbors_tsv", required=True, help="Path to CellFishing.jl neighbors_index_100.tsv")
    p.add_argument("--ref_adata", required=True, help="Reference .h5ad path")
    p.add_argument("--qry_adata", required=True, help="Query .h5ad path")
    p.add_argument("--obs", required=True, help="Comma-separated obs columns (e.g., cell_type,donor_id or cell_type,assay)")
    p.add_argument("--output_dir", required=True, help="Output directory for ranked CSVs and reference_obs.csv")
    p.add_argument("--top_k", type=int, default=100, help="Number of retrieved neighbors to export (default: 100)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    obs_cols = [c.strip() for c in args.obs.split(",") if c.strip()]

    ref = ad.read_h5ad(args.ref_adata, backed="r")
    qry = ad.read_h5ad(args.qry_adata, backed="r")
    ref_ids = ref.obs_names.astype(str).to_numpy()
    qry_ids = qry.obs_names.astype(str).to_numpy()

    usecols = ["cell"] + [f"n{i}" for i in range(1, args.top_k + 1)]
    df = pd.read_csv(args.neighbors_tsv, sep="\t", usecols=usecols)
    if len(df) != len(qry_ids):
        raise ValueError(f"Row mismatch: neighbors_tsv has {len(df)} rows vs query adata {len(qry_ids)}")

    # Map reference cell IDs -> integer positions in ref
    id_to_pos = {cid: idx for idx, cid in enumerate(ref_ids)}
    neigh_ids = df[[f"n{i}" for i in range(1, args.top_k + 1)]].to_numpy(dtype=str)
    pos_mat = np.empty(neigh_ids.shape, dtype=np.int64)
    for j in range(neigh_ids.shape[1]):
        col = neigh_ids[:, j]
        try:
            pos_mat[:, j] = [id_to_pos[c] for c in col]
        except KeyError as exc:
            raise KeyError(f"Neighbor cell ID {exc} not found in reference {args.ref_adata}") from exc

    columns = ["Query"] + [f"Result-{i}" for i in range(1, args.top_k + 1)]
    ref_obs_export = {}
    for col in obs_cols:
        ref_vals = ref.obs[col].astype(str).to_numpy()
        qry_vals = qry.obs[col].astype(str).to_numpy()
        out_name = "batch" if col == "donor_id" else col
        ref_obs_export[out_name] = ref_vals
        mat = np.column_stack([qry_vals.reshape(-1, 1), ref_vals[pos_mat]])
        pd.DataFrame(mat, columns=columns).to_csv(os.path.join(args.output_dir, f"{out_name}.csv"), index=False)

    pd.DataFrame(ref_obs_export).to_csv(os.path.join(args.output_dir, "reference_obs.csv"), index=False)
    print(f"Exported CellFishing.jl retrieval CSVs ({len(df)} queries, top-{args.top_k}) -> {args.output_dir}")


if __name__ == "__main__":
    main()
