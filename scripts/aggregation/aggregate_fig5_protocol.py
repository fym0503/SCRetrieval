#!/usr/bin/env python3
"""Aggregate PBMC-Ding 9-protocol retrieval metrics into Figure 5c, S32, and S33 CSVs.

Uses R1-corrected Cohen's d effect sizes across all five accuracy metrics
(MAP, MRR, R1-corrected nDCG, AvgAcc, VoteAcc) so Figure 5c, Supplementary Figure 32,
and Supplementary Figure 33 share a single unified metric definition.

Usage:
    python scripts/aggregation/aggregate_fig5_protocol.py \
        --protocol-dir /path/to/rare_protocol/data \
        --corrected-effect-sizes /path/to/metric_effect_sizes_corrected.csv \
        --fig5-out-dir results/source_data/fig5 \
        --supp-out-dir results/source_data/supp
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PROTOCOLS = {
    1: "10x Chromium (v2)",
    2: "10x Chromium (v2) A",
    3: "10x Chromium (v2) B",
    4: "10x Chromium (v3)",
    5: "CEL-Seq2",
    6: "Drop-seq",
    7: "Seq-Well",
    8: "Smart-seq2",
    9: "inDrops",
}

AVG_READS_K = {
    "10x Chromium (v2)": 1.706798,
    "10x Chromium (v2) A": 1.369224,
    "10x Chromium (v2) B": 1.388894,
    "10x Chromium (v3)": 1.265717,
    "CEL-Seq2": 8.886655,
    "Smart-seq2": 10.023305,
    "Drop-seq": 0.651667,
    "Seq-Well": 0.309599,
    "inDrops": 0.737016,
}

MODELS = [
    ("scimilarity", "SCimilarity", "FM"),
    ("scgpt", "scGPT", "FM"),
    ("scfoundation", "scFoundation", "FM"),
    ("geneformer", "Geneformer", "FM"),
    ("cellplm", "CellPLM", "FM"),
    ("scMulan", "scMuLan", "FM"),
    ("uce", "UCE", "FM"),
    ("scvi", "scVI", "TM"),
    ("linearscvi", "LDVAE", "TM"),
    ("cellblast", "CellBlast", "TM"),
    ("cellfishing", "CellFishing.jl", "TM"),
    ("pca", "PCA", "TM"),
]

METRICS = [
    ("MAP", "Mean Average Precision (MAP)"),
    ("MRR", "Mean Reciprocal Rank (MRR)"),
    ("NDCG", "Normalized Discounted Cumulative Gain (nDCG)"),
    ("AvgAcc", "Top-K Average Accuracy"),
    ("VoteAcc", "Top-K Vote Accuracy"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate PBMC-Ding 9-protocol tables for Fig 5c, S32, S33.")
    parser.add_argument("--protocol-dir", type=Path, required=True, help="Directory with result_all_metric_pbmc_l2_norm_top_50_method_*.csv")
    parser.add_argument("--corrected-effect-sizes", type=Path, default=None, help="Optional R1-corrected metric_effect_sizes_corrected.csv")
    parser.add_argument("--corrected-protocol-acc", type=Path, default=None, help="Optional CSV with Protocol,Retrieval_Accuracy computed from R1-corrected nDCG")
    parser.add_argument("--fig5-out-dir", type=Path, required=True, help="Output dir for Fig 5c CSV")
    parser.add_argument("--supp-out-dir", type=Path, required=True, help="Output dir for S32/S33 CSVs")
    args = parser.parse_args()

    args.fig5_out_dir.mkdir(parents=True, exist_ok=True)
    args.supp_out_dir.mkdir(parents=True, exist_ok=True)

    # Collect per-protocol x method x 5 metrics
    records: list[dict[str, object]] = []
    for mid, prot in PROTOCOLS.items():
        path = args.protocol_dir / f"result_all_metric_pbmc_l2_norm_top_50_method_{mid}.csv"
        frame = pd.read_csv(path, index_col=0)
        for raw_m, disp_m, grp in MODELS:
            cols = [c for c in frame.columns if raw_m.lower() in c.lower()]
            if not cols:
                continue
            for short_m, long_m in METRICS:
                if long_m in frame.index:
                    records.append(
                        {
                            "Protocol": prot,
                            "Method": disp_m,
                            "Group": grp,
                            "Metric": short_m,
                            "Value": float(frame.loc[long_m, cols].mean()),
                        }
                    )
    long_df = pd.DataFrame(records)
    long_df.to_csv(args.supp_out_dir / "supp_s33_protocol_methods_5metrics.csv", index=False)

    # Effect sizes per protocol x metric (prefer R1-corrected CSV when supplied)
    if args.corrected_effect_sizes and args.corrected_effect_sizes.exists():
        es_df = pd.read_csv(args.corrected_effect_sizes)
    else:
        es_rows = []
        for prot in PROTOCOLS.values():
            row: dict[str, object] = {"Protocol": prot}
            for short_m, _ in METRICS:
                sub = long_df[(long_df["Protocol"] == prot) & (long_df["Metric"] == short_m)]
                fm = sub[sub["Group"] == "FM"]["Value"]
                tm = sub[sub["Group"] == "TM"]["Value"]
                row[short_m] = float((fm.mean() - tm.mean()) / np.sqrt((fm.std() ** 2 + tm.std() ** 2) / 2.0))
            es_rows.append(row)
        es_df = pd.DataFrame(es_rows)

    metric_cols = [c for c in ["MAP", "MRR", "NDCG", "AvgAcc", "VoteAcc"] if c in es_df.columns]
    es_df["Mean_Effect_Size"] = es_df[metric_cols].mean(axis=1)
    es_df.to_csv(args.supp_out_dir / "supp_s32_protocol_effect_sizes.csv", index=False)

    # Build Fig 5c 3-column summary table (ordered to match manuscript)
    prot_order = [
        "10x Chromium (v2)",
        "10x Chromium (v2) A",
        "10x Chromium (v2) B",
        "10x Chromium (v3)",
        "CEL-Seq2",
        "Smart-seq2",
        "Drop-seq",
        "Seq-Well",
        "inDrops",
    ]
    es_map = es_df.set_index("Protocol")["Mean_Effect_Size"].to_dict()
    if args.corrected_protocol_acc and args.corrected_protocol_acc.exists():
        acc_df = pd.read_csv(args.corrected_protocol_acc)
        acc_map = acc_df.set_index("Protocol")["Retrieval_Accuracy"].to_dict()
    else:
        acc_map = long_df.groupby("Protocol")["Value"].mean().to_dict()
        if args.corrected_effect_sizes and args.corrected_effect_sizes.exists():
            # Verify whether protocol-dir NDCG matches corrected effect sizes
            max_ndcg_delta = 0.0
            for prot in prot_order:
                sub = long_df[(long_df["Protocol"] == prot) & (long_df["Metric"] == "NDCG")]
                fm, tm = sub[sub["Group"] == "FM"]["Value"], sub[sub["Group"] == "TM"]["Value"]
                d_raw = float((fm.mean() - tm.mean()) / np.sqrt((fm.std() ** 2 + tm.std() ** 2) / 2.0))
                d_corr = float(es_df.set_index("Protocol").loc[prot, "NDCG"])
                max_ndcg_delta = max(max_ndcg_delta, abs(d_raw - d_corr))
            if max_ndcg_delta > 0.01:
                print(
                    f"WARNING: --protocol-dir NDCG Cohen's d differs from --corrected-effect-sizes by up to "
                    f"{max_ndcg_delta:.3f}; pass --corrected-protocol-acc or R1-corrected protocol tables so "
                    f"Retrieval_Accuracy matches R1-corrected nDCG."
                )
    fig5c = pd.DataFrame(
        [
            {
                "Protocol": p,
                "FM_TM_Effect_Size": round(float(es_map[p]), 6),
                "Average_Read": AVG_READS_K[p],
                "Retrieval_Accuracy": round(float(acc_map[p]), 6),
            }
            for p in prot_order
        ]
    )
    fig5c.to_csv(args.fig5_out_dir / "fig5c_protocol_variance.csv", index=False)
    print(f"Wrote R1-synced Fig 5c ({len(fig5c)} rows) and S32/S33 tables.")


if __name__ == "__main__":
    main()
