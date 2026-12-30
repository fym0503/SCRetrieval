#!/usr/bin/env python3
"""Compute R1-corrected in-house AD snRNA-seq & ST metrics for Figure 6b, S39, and S40.

Evaluates raw retrieval results (``cell_type.csv``, ``disease.csv``, ``batch.csv``) against
the full Focused AD Atlas reference pool using ``quantitative_metrics/metrics.py`` (exact
rank-order Top-K Vote Accuracy, R1-corrected nDCG, Normalized Entropy, alpha-NDCG, and
14-Gini Retrieval Fairness) for both:
  - ``celltype`` mode (cell-type matching only)
  - ``celltype_disease`` mode (joint cell-type + AD/Normal condition matching)

For multi-slice spatial transcriptomics (1 Control + 2 AD MERFISH slices), queries across
all slices are pooled before computing all 21 metrics so cell-type-level Gini fairness in
``celltype_disease`` mode evaluates AD and Control populations on one unified scale across
all 12 methods.

Usage:
    python scripts/aggregation/aggregate_fig6b_inhouse.py \
        --ref-h5ad /path/to/combined_reference.h5ad \
        --sc-retrieval-dir /path/to/sc_reference \
        --st-retrieval-dirs /path/to/X4870NOHC /path/to/X5704ADHC /path/to/X5789ADHC \
        --fig6-out-dir results/source_data/fig6 \
        --supp-out-dir results/source_data/supp
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "quantitative_metrics"))
from metrics import evaluate_ranked_results, top_k_vote_accuracy  # noqa: E402

MODEL_RENAME = {
    "scvi": "scVI",
    "scvi_st": "scVI",
    "linearscvi": "LDVAE",
    "linear_scvi": "LDVAE",
    "linearscvi_st": "LDVAE",
    "pca": "PCA",
    "pca_st": "PCA",
    "cellblast": "CellBlast",
    "cellblast_st": "CellBlast",
    "cellfishing": "CellFishing.jl",
    "CellFishing": "CellFishing.jl",
    "cellplm": "CellPLM",
    "geneformer": "Geneformer",
    "scgpt": "scGPT",
    "scimilarity": "SCimilarity",
    "scmulan": "scMuLan",
    "scMulan": "scMuLan",
    "uce": "UCE",
    "scfoundation": "scFoundation",
    "scfoundation_new": "scFoundation",
}

ACC_ROWS = [
    ("Top-K Average Accuracy", "avg_acc"),
    ("Top-K Vote Accuracy", "vote_acc"),
    ("MAP", "map50"),
    ("MRR", "mrr50"),
    ("nDCG", "ndcg50"),
]


def gini_coef(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0 or np.all(x == 0):
        return 0.0
    x = np.sort(x)
    n = len(x)
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


def ct_gini(scores: np.ndarray, labels: np.ndarray) -> float:
    s = pd.Series(scores).groupby(labels).mean().dropna().to_numpy(dtype=np.float64)
    return gini_coef(s)


def eval_21_metrics(
    qry_lbl: np.ndarray,
    ret_lbl: np.ndarray,
    ret_ba: np.ndarray,
    ref_lbl: np.ndarray,
    ref_ba: np.ndarray,
    k: int = 50,
) -> dict[str, float]:
    ret_lbl = ret_lbl[:, :k]
    ret_ba = ret_ba[:, :k]
    matches = ret_lbl == qry_lbl[:, None]
    n = len(qry_lbl)

    vote_list, _ = top_k_vote_accuracy(list(qry_lbl), ret_lbl.tolist(), k=k)
    vote_scores = np.asarray(vote_list, dtype=np.float64)

    avg_scores = matches.mean(axis=1).astype(np.float64)
    cum_hits = np.cumsum(matches, axis=1)
    ranks = np.arange(1, k + 1, dtype=np.float64)[None, :]
    n_hits = matches.sum(axis=1)
    map_scores = np.where(n_hits > 0, ((cum_hits / ranks) * matches).sum(axis=1) / np.maximum(n_hits, 1), 0.0)
    first_hit = np.argmax(matches, axis=1)
    has_hit = matches.any(axis=1)
    mrr_scores = np.where(has_hit, 1.0 / (first_hit + 1.0), 0.0)

    res = evaluate_ranked_results(qry_lbl, ret_lbl, ret_ba, ref_lbl, ref_ba, k=k, alpha=0.5)
    ndcg_scores = np.asarray(res["ndcg_scores"], dtype=np.float64)
    ent_scores = np.asarray(res["normalized_entropy_scores"], dtype=np.float64)
    andcg_scores = np.asarray(res["alpha_ndcg_scores"], dtype=np.float64)

    ginis = {}
    for name, arr in [
        ("vote_acc", vote_scores),
        ("avg_acc", avg_scores),
        ("map50", map_scores),
        ("ndcg50", ndcg_scores),
        ("mrr50", mrr_scores),
        ("norm_entropy", ent_scores),
        ("alpha_ndcg", andcg_scores),
    ]:
        ginis[f"{name}_gini"] = gini_coef(arr)
        ginis[f"{name}_ct_gini"] = ct_gini(arr, qry_lbl)

    acc_mean = float(np.mean([vote_scores.mean(), avg_scores.mean(), map_scores.mean(), ndcg_scores.mean(), mrr_scores.mean()]))
    div_mean = float(0.5 * (ent_scores.mean() + andcg_scores.mean()))
    fair_mean = float(1.0 - np.mean(list(ginis.values())))

    out = {
        "vote_acc": float(vote_scores.mean()),
        "avg_acc": float(avg_scores.mean()),
        "map50": float(map_scores.mean()),
        "ndcg50": float(ndcg_scores.mean()),
        "mrr50": float(mrr_scores.mean()),
        "norm_entropy": float(ent_scores.mean()),
        "alpha_ndcg": float(andcg_scores.mean()),
        "accuracy_composite": acc_mean,
        "diversity_composite": div_mean,
        "fairness_composite": fair_mean,
    }
    out.update(ginis)
    return out


def normalize_disease(arr: np.ndarray) -> np.ndarray:
    mapping = {"Normal": "NO", "Control": "NO", "Healthy": "NO", "NO": "NO", "AD": "AD"}
    return np.array([mapping.get(str(x), str(x)) for x in arr], dtype=object)


def load_retrieval_arrays(
    model_dir: Path,
    k: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cols = ["Query"] + [f"Result-{i}" for i in range(1, k + 1)]
    ct_df = pd.read_csv(model_dir / "cell_type.csv", usecols=cols)
    ba_df = pd.read_csv(model_dir / "batch.csv", usecols=cols)
    dis_df = pd.read_csv(model_dir / "disease.csv", usecols=cols)

    q_ct = ct_df["Query"].astype(str).to_numpy()
    r_ct = ct_df[cols[1:]].astype(str).to_numpy()
    r_ba = ba_df[cols[1:]].astype(str).to_numpy()

    q_dis = normalize_disease(dis_df["Query"].astype(str).to_numpy())
    r_dis = np.vectorize(lambda s: {"Normal": "NO", "Control": "NO", "Healthy": "NO"}.get(str(s), str(s)))(
        dis_df[cols[1:]].astype(str).to_numpy()
    )
    q_joint = np.array([f"{c}_{d}" for c, d in zip(q_ct, q_dis)], dtype=object)
    r_joint = np.char.add(np.char.add(r_ct.astype(str), "_"), r_dis.astype(str))
    return q_ct, r_ct, r_ba, q_joint, r_joint


def eval_retrieval_folder(
    model_dir: Path,
    ref_ct: np.ndarray,
    ref_dis: np.ndarray,
    ref_ba: np.ndarray,
    k: int = 50,
) -> tuple[dict[str, float], dict[str, float]]:
    q_ct, r_ct, r_ba, q_joint, r_joint = load_retrieval_arrays(model_dir, k=k)
    ref_joint = np.array([f"{c}_{d}" for c, d in zip(ref_ct, ref_dis)], dtype=object)
    m_ct = eval_21_metrics(q_ct, r_ct, r_ba, ref_ct, ref_ba, k=k)
    m_joint = eval_21_metrics(q_joint, r_joint, r_ba, ref_joint, ref_ba, k=k)
    return m_ct, m_joint


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate in-house AD snRNA/ST retrieval metrics.")
    parser.add_argument("--ref-h5ad", type=Path, required=True, help="Focused AD Atlas combined_reference.h5ad")
    parser.add_argument("--sc-retrieval-dir", type=Path, default=None, help="Directory with per-model scRNA retrieval CSVs")
    parser.add_argument("--st-retrieval-dirs", type=Path, nargs="*", default=[], help="List of per-slice ST retrieval dirs")
    parser.add_argument("--k", type=int, default=50)
    parser.add_argument("--fig6-out-dir", type=Path, required=True)
    parser.add_argument("--supp-out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.fig6_out_dir.mkdir(parents=True, exist_ok=True)
    args.supp_out_dir.mkdir(parents=True, exist_ok=True)

    ref = ad.read_h5ad(args.ref_h5ad, backed="r")
    ref_ct = ref.obs["celltype"].astype(str).to_numpy()
    ref_dis = normalize_disease(ref.obs["Disease"].astype(str).to_numpy())
    ref_ba = ref.obs["Study"].astype(str).to_numpy()

    if args.sc_retrieval_dir and args.sc_retrieval_dir.is_dir():
        rows_ct, rows_joint = [], []
        for sub in sorted(args.sc_retrieval_dir.iterdir()):
            if not sub.is_dir() or sub.name not in MODEL_RENAME:
                continue
            if not (sub / "cell_type.csv").exists():
                continue
            disp = MODEL_RENAME[sub.name]
            m_ct, m_joint = eval_retrieval_folder(sub, ref_ct, ref_dis, ref_ba, k=args.k)
            rows_ct.append({"method": disp, "mode": "celltype", **m_ct})
            rows_joint.append({"method": disp, "mode": "celltype_disease", **m_joint})
        sc_full = pd.DataFrame(rows_ct + rows_joint)
        sc_full.to_csv(args.supp_out_dir / "supp_s39_inhouse_sc_full_metrics.csv", index=False)

        # Build Fig 6b scRNA 5-metric table (Cell Type + Disease)
        jdf = pd.DataFrame(rows_joint).set_index("method")
        order = jdf["accuracy_composite"].sort_values(ascending=False).index.tolist()
        fig6b_sc = pd.DataFrame(
            {"metric": [label for label, _ in ACC_ROWS], **{m: [jdf.loc[m, col] for _, col in ACC_ROWS] for m in order}}
        )
        fig6b_sc.to_csv(args.fig6_out_dir / "fig6b_inhouse_sc_acc.csv", index=False)
        print(f"Wrote scRNA Fig 6b and S39 tables ({len(order)} models)")

    if args.st_retrieval_dirs:
        ref_joint = np.array([f"{c}_{d}" for c, d in zip(ref_ct, ref_dis)], dtype=object)
        pooled: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
        for sdir in args.st_retrieval_dirs:
            for sub in sorted(sdir.iterdir()):
                if not sub.is_dir() or sub.name not in MODEL_RENAME:
                    continue
                if not (sub / "cell_type.csv").exists():
                    continue
                disp = MODEL_RENAME[sub.name]
                pooled.setdefault(disp, []).append(load_retrieval_arrays(sub, k=args.k))

        rows_st = []
        for disp in sorted(pooled.keys()):
            chunks = pooled[disp]
            q_ct = np.concatenate([c[0] for c in chunks], axis=0)
            r_ct = np.concatenate([c[1] for c in chunks], axis=0)
            r_ba = np.concatenate([c[2] for c in chunks], axis=0)
            q_joint = np.concatenate([c[3] for c in chunks], axis=0)
            r_joint = np.concatenate([c[4] for c in chunks], axis=0)
            m_ct = eval_21_metrics(q_ct, r_ct, r_ba, ref_ct, ref_ba, k=args.k)
            m_joint = eval_21_metrics(q_joint, r_joint, r_ba, ref_joint, ref_ba, k=args.k)
            rows_st.append({"method": disp, "mode": "celltype", **m_ct})
            rows_st.append({"method": disp, "mode": "celltype_disease", **m_joint})

        st_mean = pd.DataFrame(rows_st)
        st_mean.to_csv(args.supp_out_dir / "supp_s40_inhouse_st_full_metrics.csv", index=False)

        jdf = st_mean[st_mean["mode"] == "celltype_disease"].set_index("method")
        order = jdf["accuracy_composite"].sort_values(ascending=False).index.tolist()
        fig6b_st = pd.DataFrame(
            {"metric": [label for label, _ in ACC_ROWS], **{m: [jdf.loc[m, col] for _, col in ACC_ROWS] for m in order}}
        )
        fig6b_st.to_csv(args.fig6_out_dir / "fig6b_inhouse_st_acc.csv", index=False)
        print(f"Wrote ST Fig 6b and S40 tables ({len(order)} models pooled across {len(args.st_retrieval_dirs)} slices)")


if __name__ == "__main__":
    main()
