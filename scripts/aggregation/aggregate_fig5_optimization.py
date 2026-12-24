#!/usr/bin/env python3
"""Aggregate Pancreas Smart-seq2 optimization results into Figure 5f-5k CSVs.

Reads the R1-corrected Pancreas Compress-Adapt (scVI dimensionality compression) and
scGPT fine-tuning (ECS / DAB / DSBN grid) metric tables and emits the standardized CSVs
used by ``scripts/figures/fig5/fig5{f,g,h,i,j,k}_*.py``.

Usage:
    python scripts/aggregation/aggregate_fig5_optimization.py \
        --scvi-ct /path/to/scvi_finetune_updated_CT.csv \
        --scvi-be /path/to/scvi_finetune_updated_BE.csv \
        --scvi-fair /path/to/scvi_finetune_updated_FAIR_1minus.csv \
        --scgpt-dir /path/to/figure5_i_k \
        --output-dir results/source_data/fig5
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

MODEL_RENAME = {
    "scimilarity": "SCimilarity",
    "geneformer": "Geneformer",
    "cellplm": "CellPLM",
    "scgpt": "scGPT",
    "scMulan": "scMuLan",
    "scmulan": "scMuLan",
    "uce": "UCE",
    "scfoundation": "scFoundation",
    "scvi": "scVI",
}


def format_scvi_table(src: Path, dst: Path) -> None:
    df = pd.read_csv(src)
    first_col = df.columns[0]
    df = df.rename(columns={first_col: "Model"})
    df["Model"] = df["Model"].map(lambda m: MODEL_RENAME.get(str(m), str(m)))
    col_rename = {}
    for c in df.columns[1:]:
        if "32" in c:
            col_rename[c] = "VAE-32"
        elif "64" in c:
            col_rename[c] = "VAE-64"
        elif "128" in c:
            col_rename[c] = "VAE-128"
        elif "256" in c:
            col_rename[c] = "VAE-256"
        elif "orig" in c.lower():
            col_rename[c] = "Original"
    df = df.rename(columns=col_rename)
    keep = ["Model", "Original", "VAE-32", "VAE-64", "VAE-128", "VAE-256"]
    df[[c for c in keep if c in df.columns]].to_csv(dst, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Fig 5f-5k optimization source CSVs.")
    parser.add_argument("--scvi-ct", type=Path, required=True)
    parser.add_argument("--scvi-be", type=Path, required=True)
    parser.add_argument("--scvi-fair", type=Path, required=True)
    parser.add_argument("--scgpt-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    format_scvi_table(args.scvi_ct, args.output_dir / "fig5f_compress_adapt_acc.csv")
    format_scvi_table(args.scvi_be, args.output_dir / "fig5g_compress_adapt_div.csv")
    format_scvi_table(args.scvi_fair, args.output_dir / "fig5h_compress_adapt_fair.csv")

    for src_name, dst_name in [
        ("scgpt_accuracy.csv", "fig5i_scgpt_finetune_acc.csv"),
        ("scgpt_diversity.csv", "fig5j_scgpt_finetune_div.csv"),
        ("scgpt_fairness_gini.csv", "fig5k_scgpt_finetune_fair_gini.csv"),
    ]:
        src = args.scgpt_dir / src_name
        if src.exists():
            pd.read_csv(src).to_csv(args.output_dir / dst_name, index=False)

    print(f"Wrote Figure 5f-5k CSVs to {args.output_dir}")


if __name__ == "__main__":
    main()
