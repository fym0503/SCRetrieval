#!/usr/bin/env python3
"""Upstream aggregator for Supplementary Figures S23, S27, S28, S29 & Extended R19.

Recomputes Top-K AUROC (S23), fixed percentile threshold sensitivity (S27), and
local-window adaptive vs. fixed-10% novel-cell detection metrics (S28, S29) directly
from per-experiment ``.npz`` similarity/distance score archives (``experiments.csv`` +
``<dataset>_<model>.npz``), and optionally aggregates leave-one-cell-type-out extension
matrices (Arterial-Aorta, Arterial-RCA, Muscle-Aging -> ``supp_r19_novel_extension_3ds.csv``).

CellFishing.jl native LSH distances are inverted (``1.0 / mean_dist``) prior to AUROC
and threshold evaluation on the four primary benchmarks; extension score matrices store
negated distances directly.

Usage:
    python scripts/aggregation/aggregate_supp_s23_s29_novel.py \
        --novel-data-dir /path/to/data/novel \
        --output-dir results/source_data/supp
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "downstream_analysis" / "novel_celltype_detection"))
from adaptive_threshold import adaptive_novel_threshold  # noqa: E402

MODEL_MAP = {
    "cellblast": "CellBlast",
    "cellfishing": "CellFishing.jl",
    "cellplm": "CellPLM",
    "geneformer": "Geneformer",
    "linearscvi": "LDVAE",
    "pca": "PCA",
    "scfoundation": "scFoundation",
    "scgpt": "scGPT",
    "scimilarity": "SCimilarity",
    "scmulan": "scMuLan",
    "scvi": "scVI",
    "uce": "UCE",
}

K_LIST = (1, 2, 3, 4, 5, 10, 20, 30)
RATIO_LIST = (5, 10, 15, 20, 25, 30)


def exact_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Tie-aware AUROC (equivalent to Mann-Whitney U with midranks)."""
    neg_sorted = np.sort(neg_scores)
    left = np.searchsorted(neg_sorted, pos_scores, side="left")
    right = np.searchsorted(neg_sorted, pos_scores, side="right")
    return float(np.mean((left + right) / (2.0 * len(neg_sorted))))


def binary_metrics(is_novel: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """Evaluate precision, recall, and F1 with strict `< threshold` novel prediction."""
    pred = scores < threshold
    tp = int((pred & is_novel).sum())
    fp = int(pred.sum()) - tp
    fn = int(is_novel.sum()) - tp
    tn = int(len(is_novel)) - tp - fp - fn
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * tp / max(2 * tp + fp + fn, 1))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": prec, "recall": rec, "f1": f1}


def macro_aggregate(df: pd.DataFrame, param: str, cols: list[str]) -> pd.DataFrame:
    """Two-level macro averaging: first within (dataset, model, param, held_out_type), then across held_out_type."""
    keys = ["dataset", "model", param]
    return (
        df.groupby(keys + ["held_out_type"])[cols]
        .mean()
        .groupby(keys)[cols]
        .mean()
        .reset_index()
    )


def run_primary_novel(novel_dir: Path, out_dir: Path) -> None:
    exp_df = pd.read_csv(novel_dir / "experiments.csv")
    auroc_rows: list[dict[str, object]] = []
    ratio_rows: list[dict[str, object]] = []
    adapt_rows: list[dict[str, object]] = []

    for (ds, raw_m), grp in exp_df.groupby(["dataset", "model"]):
        npz_path = novel_dir / f"{ds}_{raw_m}.npz"
        if not npz_path.is_file():
            continue
        disp_m = MODEL_MAP.get(str(raw_m).lower(), str(raw_m))
        is_cf = str(raw_m).lower() == "cellfishing"

        with np.load(npz_path, allow_pickle=False) as z:
            for row in grp.itertuples(index=False):
                eid = row.experiment_id
                known = z[f"{eid}_known"]
                novel = z[f"{eid}_novel"]
                if known.ndim == 1:
                    known = known[:, None]
                if novel.ndim == 1:
                    novel = novel[:, None]

                # S23: Top-K AUROC
                for k in K_LIST:
                    k_eff = min(k, known.shape[1], novel.shape[1])
                    sk = np.mean(known[:, :k_eff], axis=1)
                    sn = np.mean(novel[:, :k_eff], axis=1)
                    if is_cf:
                        sk = 1.0 / np.maximum(sk, 1e-12)
                        sn = 1.0 / np.maximum(sn, 1e-12)
                    auroc_rows.append({
                        "dataset": ds,
                        "model": disp_m,
                        "held_out_type": row.held_out_type,
                        "k": k,
                        "auroc": exact_auroc(sk, sn),
                    })

                # Top-1 scores for S27 (source dtype) & S28/S29 (float64)
                k1_native = known[:, 0]
                n1_native = novel[:, 0]
                if is_cf:
                    k1_native = 1.0 / np.maximum(k1_native, 1e-12)
                    n1_native = 1.0 / np.maximum(n1_native, 1e-12)
                scores_native = np.concatenate([n1_native, k1_native])
                scores = scores_native.astype(np.float64)
                y_novel = np.concatenate([np.ones(len(n1_native), dtype=bool), np.zeros(len(k1_native), dtype=bool)])

                # S27: Fixed percentile ratios 5..30%
                for pct in RATIO_LIST:
                    cut = np.percentile(scores_native, pct)
                    m = binary_metrics(y_novel, scores_native, cut)
                    ratio_rows.append({
                        "dataset": ds, "model": disp_m, "held_out_type": row.held_out_type,
                        "threshold": pct, "recall": m["recall"], "precision": m["precision"], "f1": m["f1"],
                    })

                # S29: Fixed 10% vs adaptive 5%-window (min 5 cells)
                cut_f10 = float(np.percentile(scores, 10))
                m_f10 = binary_metrics(y_novel, scores, cut_f10)
                w = max(5, int(round(0.05 * len(scores))))
                res_adp = adaptive_novel_threshold(scores, window_size=w)
                m_adp = binary_metrics(y_novel, scores, float(res_adp["threshold"]))
                for mode, m in (("fixed_ratio", m_f10), ("adaptive", m_adp)):
                    adapt_rows.append({
                        "dataset": ds, "model": disp_m, "held_out_type": row.held_out_type,
                        "method": mode, "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                    })

    out_dir.mkdir(parents=True, exist_ok=True)
    # Write S23
    df_s23 = pd.DataFrame(auroc_rows)
    s23_agg = macro_aggregate(df_s23, "k", ["auroc"]).rename(columns={"auroc": "mean_auroc"})[["dataset", "model", "k", "mean_auroc"]]
    s23_agg.to_csv(out_dir / "supp_s23_novel_topk_auroc.csv", index=False)

    # Write S27
    df_s27 = pd.DataFrame(ratio_rows)
    s27_agg = macro_aggregate(df_s27, "threshold", ["recall", "precision", "f1"])[["dataset", "model", "threshold", "recall", "precision", "f1"]]
    s27_agg.to_csv(out_dir / "supp_s27_novel_fixed_ratios.csv", index=False)

    # Write S29 model means + delta (pp)
    df_s29 = pd.DataFrame(adapt_rows)
    s29_means = macro_aggregate(df_s29, "method", ["precision", "recall", "f1"]).rename(columns={"model": "model_label"})[["dataset", "model_label", "method", "precision", "recall", "f1"]]
    s29_means.to_csv(out_dir / "supp_s29_adaptive_model_means.csv", index=False)

    piv_f = s29_means[s29_means["method"] == "fixed_ratio"].set_index(["dataset", "model_label"])
    piv_a = s29_means[s29_means["method"] == "adaptive"].set_index(["dataset", "model_label"])
    delta = ((piv_a[["recall", "precision", "f1"]] - piv_f[["recall", "precision", "f1"]]) * 100.0).reset_index()
    delta = delta.rename(columns={"model_label": "model"})
    delta.to_csv(out_dir / "supp_s29_adaptive_delta_pp.csv", index=False)
    print(f"Wrote S23 ({len(s23_agg)}), S27 ({len(s27_agg)}), S29 ({len(s29_means)}/{len(delta)}) -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate S23, S27, S28, S29 novel-cell detection tables from raw .npz scores.")
    parser.add_argument("--novel-data-dir", type=Path, required=True, help="Directory with experiments.csv and <dataset>_<model>.npz")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "source_data" / "supp")
    args = parser.parse_args()
    run_primary_novel(args.novel_data_dir, args.output_dir)


if __name__ == "__main__":
    main()
