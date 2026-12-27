#!/usr/bin/env python3
"""
Unified, deterministic, end-to-end reproduction & verification driver for SCRetrieval.

Evaluates all available dataset x method pairs across the 8 main benchmarks using a SINGLE
code path:
  - Retrieval: exact manuscript FAISS IVF-Flat cosine index (IndexIVFFlat(IndexFlatL2, D, 32,
    METRIC_INNER_PRODUCT) + L2 normalization, nprobe=4, deterministic k-means FAISS default seed=1234), or
    CellFishing.jl neighbors_index_100.tsv.
  - Metrics: SCRetrieval/quantitative_metrics/metrics.py (zero duplicated metric formulas).
    Computes all 5 accuracy metrics + accuracy composite, normalized entropy + alpha-NDCG +
    diversity composite, all 14 Gini indices + retrieval fairness (1 - mean(14 Gini)), and
    the exact eligible-pool random baseline.
  - Optional parity verification against a reference CSV (--verify-against).

Usage:
  python scripts/reproduce_benchmark.py --data_dir ./data --output_csv ./results_reproduced.csv
  python scripts/reproduce_benchmark.py --data_dir ./data --datasets Pancreas Arterial-RCA --output_csv ./check.csv
"""
import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "quantitative_metrics"))
sys.path.insert(0, str(REPO_ROOT / "retrieval"))

import metrics as M  # noqa: E402

try:
    import faiss  # noqa: E402
    from faiss_retrieval import similarity_search  # noqa: E402
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


FM_METHODS = [
    ("scfoundation", "scFoundation"),
    ("uce", "UCE"),
    ("scimilarity", "SCimilarity"),
    ("cellplm", "CellPLM"),
    ("scgpt", "scGPT"),
    ("scmulan", "scMuLan"),
    ("geneformer", "Geneformer"),
]
TM_METHODS = [
    ("cellfishing", "CellFishing.jl"),
    ("scvi", "scVI"),
    ("linearscvi", "LDVAE"),
    ("cellblast", "CellBlast"),
    ("pca", "PCA"),
]
ALL_METHODS = FM_METHODS + TM_METHODS


def exact_random_baseline(qry_ct, ref_ct):
    pq = pd.Series(qry_ct).value_counts(normalize=True)
    pr = pd.Series(ref_ct).value_counts(normalize=True)
    common = pq.index.intersection(pr.index)
    return float((pq.loc[common] * pr.loc[common]).sum())


def search_top_k(ref_emb, qry_emb, k=50, backend="faiss"):
    """Run exact manuscript FAISS IVF-Flat cosine retrieval (or exact fallback if faiss unavailable)."""
    ref_emb = np.ascontiguousarray(ref_emb, dtype=np.float32)
    qry_emb = np.ascontiguousarray(qry_emb, dtype=np.float32)
    if backend == "faiss":
        if not HAS_FAISS:
            raise RuntimeError("faiss is not installed; install faiss-cpu or pass --backend exact")
        all_emb = np.concatenate([qry_emb, ref_emb], axis=0)
        q_idx = np.arange(len(qry_emb))
        r_idx = np.arange(len(qry_emb), len(qry_emb) + len(ref_emb))
        args = SimpleNamespace(faiss_search="L2", retrieved_for_each_cell=k)
        _, I = similarity_search(args, all_emb, q_idx, r_idx)
        return I
    # Exact brute-force L2-normalized inner product (cosine) fallback
    re_n = ref_emb / np.maximum(np.linalg.norm(ref_emb, axis=1, keepdims=True), 1e-12)
    qe_n = qry_emb / np.maximum(np.linalg.norm(qry_emb, axis=1, keepdims=True), 1e-12)
    I_list = []
    for s in range(0, len(qe_n), 2048):
        sims = qe_n[s:s + 2048] @ re_n.T
        tp = np.argpartition(-sims, k, axis=1)[:, :k]
        ri = np.arange(len(tp))[:, None]
        oi = np.argsort(-sims[ri, tp], axis=1)
        I_list.append(tp[ri, oi])
    return np.vstack(I_list)


def evaluate_official_metrics(qry_ct, ret_ct, ret_ba, ref_ct, ref_ba, k=50):
    """Single source of truth: calls SCRetrieval/quantitative_metrics/metrics.py directly."""
    ctm = M.compute_cell_type_matching_metrics(list(qry_ct), ret_ct[:, :k], k=k, reference_labels=ref_ct)
    bdm = M.compute_batch_diversity_metrics(
        list(qry_ct), ret_ct[:, :k], ret_ba[:, :k],
        alpha=0.5, k=k, reference_labels=ref_ct, reference_batches=ref_ba,
    )
    bal = M.compute_balanced_metrics(list(qry_ct), ret_ct[:, :k], k=k, reference_labels=ref_ct)

    acc_comp = float(np.mean([
        ctm["Top-K Vote Accuracy"],
        ctm["Top-K Average Accuracy"],
        ctm["Mean Average Precision (MAP)"],
        ctm["Normalized Discounted Cumulative Gain (nDCG)"],
        ctm["Mean Reciprocal Rank (MRR)"],
    ]))
    div_comp = float(0.5 * (bdm["Average Entropy"] + bdm["Average α-NDCG"]))
    ginis = [
        bal["Top-K Vote Accuracy_gini"], bal["Top-K Vote Accuracy_celltype_gini"],
        bal["Top-K Average Accuracy_gini"], bal["Top-K Average Accuracy_celltype_gini"],
        bal["MAP_gini"], bal["MAP_celltype_gini"],
        bal["nDCG_gini"], bal["nDCG_celltype_gini"],
        bal["MRR_gini"], bal["MRR_celltype_gini"],
        bdm["Entropy_gini"], bdm["Entropy_cell_type_gini"],
        bdm["α-NDCG_gini"], bdm["α-NDCG_cell_type_gini"],
    ]
    fair_comp = float(1.0 - np.mean(ginis))
    return {
        "vote_acc": float(ctm["Top-K Vote Accuracy"]),
        "avg_acc": float(ctm["Top-K Average Accuracy"]),
        "map50": float(ctm["Mean Average Precision (MAP)"]),
        "ndcg50": float(ctm["Normalized Discounted Cumulative Gain (nDCG)"]),
        "mrr50": float(ctm["Mean Reciprocal Rank (MRR)"]),
        "accuracy_composite": acc_comp,
        "norm_entropy": float(bdm["Average Entropy"]),
        "alpha_ndcg": float(bdm["Average α-NDCG"]),
        "diversity_composite": div_comp,
        "fairness_composite": fair_comp,
    }


def eval_cellfishing_tsv(tsv_path, ref_ad, qry_ad, ct_col, ba_col, k=50):
    ref_ids = ref_ad.obs_names.astype(str).to_numpy()
    ref_ct = ref_ad.obs[ct_col].astype(str).to_numpy()
    ref_ba = ref_ad.obs[ba_col].astype(str).to_numpy()
    qry_ct = qry_ad.obs[ct_col].astype(str).to_numpy()
    df = pd.read_csv(tsv_path, sep="\t", usecols=["cell"] + [f"n{i}" for i in range(1, k + 1)])
    id2pos = {cid: idx for idx, cid in enumerate(ref_ids)}
    neigh = df[[f"n{i}" for i in range(1, k + 1)]].to_numpy(dtype=str)
    pos = np.empty(neigh.shape, dtype=np.int64)
    for j in range(k):
        pos[:, j] = [id2pos[c] for c in neigh[:, j]]
    ret_ct = ref_ct[pos]
    ret_ba = ref_ba[pos]
    out = evaluate_official_metrics(qry_ct, ret_ct, ret_ba, ref_ct, ref_ba, k=k)
    out["random_baseline"] = exact_random_baseline(qry_ct, ref_ct)
    return out


def eval_paired_dataset(ds_name, ref_h5ad, qry_h5ad, emb_resolver, ct_col, ba_col, methods_filter, backend, k=50):
    ref_ad = ad.read_h5ad(ref_h5ad, backed="r")
    qry_ad = ad.read_h5ad(qry_h5ad, backed="r")
    ref_ct = ref_ad.obs[ct_col].astype(str).to_numpy()
    ref_ba = ref_ad.obs[ba_col].astype(str).to_numpy()
    qry_ct = qry_ad.obs[ct_col].astype(str).to_numpy()
    rb = exact_random_baseline(qry_ct, ref_ct)

    rows = []
    for key, disp in ALL_METHODS:
        if methods_filter and key not in methods_filter and disp not in methods_filter:
            continue
        spec = emb_resolver(key)
        if spec is None:
            continue
        kind = spec[0]
        if kind == "tsv":
            res = eval_cellfishing_tsv(spec[1], ref_ad, qry_ad, ct_col, ba_col, k=k)
        elif kind == "npy_pair":
            re = np.load(spec[1]).astype(np.float32)
            qe = np.load(spec[2]).astype(np.float32)
            if re.shape[0] != ref_ad.n_obs or qe.shape[0] != qry_ad.n_obs:
                raise ValueError(f"{ds_name}/{disp}: shape mismatch ref {re.shape[0]} vs {ref_ad.n_obs}, qry {qe.shape[0]} vs {qry_ad.n_obs}")
            I = search_top_k(re, qe, k=k, backend=backend)
            res = evaluate_official_metrics(qry_ct, ref_ct[I], ref_ba[I], ref_ct, ref_ba, k=k)
            res["random_baseline"] = rb
        else:
            continue
        res["dataset"] = ds_name
        res["method"] = disp
        rows.append(res)
        print(f"  [{ds_name:14s}] {disp:14s}: Acc={res['accuracy_composite']:.4f} (Avg={res['avg_acc']:.4f}, RB={rb:.4f}) Div={res['diversity_composite']:.4f} aNDCG={res['alpha_ndcg']:.4f} Fair={res['fairness_composite']:.4f}", flush=True)
    return rows


def eval_lopo_dataset(ds_name, h5ad_path, split_pattern, n_splits, emb_dir, ct_col, ba_col, methods_filter, backend, k=50):
    adata = ad.read_h5ad(h5ad_path, backed="r")
    all_ct = adata.obs[ct_col].astype(str).to_numpy()
    all_ba = adata.obs[ba_col].astype(str).to_numpy()
    splits = [np.load(split_pattern.format(i=i)) for i in range(1, n_splits + 1)]
    all_i = np.arange(len(all_ct))

    rbs = [exact_random_baseline(all_ct[q], all_ct[np.setdiff1d(all_i, q)]) for q in splits]
    rb_mean = float(np.mean(rbs))

    rows = []
    for key, disp in ALL_METHODS:
        if methods_filter and key not in methods_filter and disp not in methods_filter:
            continue
        if key == "cellfishing":
            cf_dirs = [Path(h5ad_path).parent / f"cellfishing_{i}_method" for i in range(1, n_splits + 1)]
            if all((d / f"{ct_col}.csv").exists() and (d / f"{ba_col}.csv").exists() for d in cf_dirs):
                split_res = []
                for qidx, d in zip(splits, cf_dirs):
                    ridx = np.setdiff1d(all_i, qidx)
                    ct_df = pd.read_csv(d / f"{ct_col}.csv")
                    ba_df = pd.read_csv(d / f"{ba_col}.csv")
                    qry_ct = ct_df["Query"].astype(str).to_numpy()
                    ret_ct = ct_df[[f"Result-{j}" for j in range(1, k + 1)]].astype(str).to_numpy()
                    ret_ba = ba_df[[f"Result-{j}" for j in range(1, k + 1)]].astype(str).to_numpy()
                    split_res.append(evaluate_official_metrics(qry_ct, ret_ct, ret_ba, all_ct[ridx], all_ba[ridx], k=k))
                agg = {col: float(np.mean([r[col] for r in split_res])) for col in split_res[0]}
                agg["random_baseline"] = rb_mean
                agg["dataset"] = ds_name
                agg["method"] = disp
                rows.append(agg)
                print(f"  [{ds_name:14s}] {disp:14s}: Acc={agg['accuracy_composite']:.4f} (Avg={agg['avg_acc']:.4f}, RB={rb_mean:.4f}) Div={agg['diversity_composite']:.4f} aNDCG={agg['alpha_ndcg']:.4f} Fair={agg['fairness_composite']:.4f}", flush=True)
            continue
        split_embs = []
        fm_path = emb_dir / f"embeds_{key}.npy"
        if fm_path.exists():
            E = np.load(fm_path).astype(np.float32)
            split_embs = [E] * n_splits
        else:
            tm_paths = [emb_dir / key / f"method_{i}.npy" for i in range(1, n_splits + 1)]
            if all(p.exists() for p in tm_paths):
                split_embs = [np.load(p).astype(np.float32) for p in tm_paths]
        if not split_embs:
            continue
        split_res = []
        for qidx, E in zip(splits, split_embs):
            ridx = np.setdiff1d(all_i, qidx)
            I = search_top_k(E[ridx], E[qidx], k=k, backend=backend)
            ref_ct, ref_ba = all_ct[ridx], all_ba[ridx]
            qry_ct = all_ct[qidx]
            split_res.append(evaluate_official_metrics(qry_ct, ref_ct[I], ref_ba[I], ref_ct, ref_ba, k=k))
        agg = {col: float(np.mean([r[col] for r in split_res])) for col in split_res[0]}
        agg["random_baseline"] = rb_mean
        agg["dataset"] = ds_name
        agg["method"] = disp
        rows.append(agg)
        print(f"  [{ds_name:14s}] {disp:14s}: Acc={agg['accuracy_composite']:.4f} (Avg={agg['avg_acc']:.4f}, RB={rb_mean:.4f}) Div={agg['diversity_composite']:.4f} aNDCG={agg['alpha_ndcg']:.4f} Fair={agg['fairness_composite']:.4f}", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description="Unified SCRetrieval benchmark reproduction & parity checker.")
    p.add_argument("--data_dir", type=Path, default=REPO_ROOT / "data", help="Root data directory")
    p.add_argument("--datasets", nargs="*", default=None, help="Subset of dataset names to run")
    p.add_argument("--methods", nargs="*", default=None, help="Subset of method keys/names to run")
    p.add_argument("--backend", choices=["faiss", "exact"], default="faiss" if HAS_FAISS else "exact")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--output_csv", type=Path, required=True)
    p.add_argument("--verify_against", type=Path, default=None, help="Optional reference CSV to check parity")
    args = p.parse_args()

    D = args.data_dir
    ds_set = set(args.datasets) if args.datasets else None
    m_set = set(args.methods) if args.methods else None
    all_rows = []

    if (ds_set is None or "Pancreas" in ds_set) and (D / "Pancreas/pancreas.h5ad").exists():
        emb_dir = D / "Pancreas/embeddings/Pancreas/embeddings"
        if not emb_dir.exists():
            emb_dir = D / "Pancreas/embeddings"
        all_rows.extend(eval_lopo_dataset(
            "Pancreas", D / "Pancreas/pancreas.h5ad", str(D / "Pancreas/split_{i}_query_index_method.npy"),
            4, emb_dir, "celltype", "tech", m_set, args.backend, k=args.k,
        ))

    if (ds_set is None or "PBMC-Ding" in ds_set) and (D / "PBMC-Ding/PBMC-Ding.h5ad").exists():
        emb_dir = D / "PBMC-Ding/embeddings"
        all_rows.extend(eval_lopo_dataset(
            "PBMC-Ding", D / "PBMC-Ding/PBMC-Ding.h5ad", str(D / "PBMC-Ding/split_{i}_query_index_method.npy"),
            9, emb_dir, "CellType", "Method", m_set, args.backend, k=args.k,
        ))

    # Paired datasets
    def _first_existing(cands):
        for c in cands:
            if all(Path(x).exists() for x in c[1:]):
                return c
        return None

    muscle_dir = D / "Muscle-Aging" if (D / "Muscle-Aging").exists() else D / "Muscle-aging"
    paired_specs = [
        ("Cerebellum-dev", D / "Cerebellum-dev/human.h5ad", D / "Cerebellum-dev/mouse.h5ad", "cell_type", "assay",
         lambda k: _first_existing([
             ("tsv", D / "Cerebellum-dev/cellfishing_h2m/neighbors_index_100.tsv") if k == "cellfishing" else ("none", "/__nonexistent__"),
             ("npy_pair", D / f"Cerebellum-dev/embeddings/mouse_human_{k}/human_cerebellum_{k}.npy", D / f"Cerebellum-dev/embeddings/mouse_human_{k}/mouse_cerebellum_{k}.npy"),
             ("npy_pair", D / f"Cerebellum-dev/embeddings/human_cerebellum_{k}.npy", D / f"Cerebellum-dev/embeddings/mouse_cerebellum_{k}.npy"),
         ])),
        ("Muscle-Aging", muscle_dir / "human.h5ad", muscle_dir / "mouse.h5ad", "cell_type", "assay",
         lambda k: _first_existing([
             ("tsv", muscle_dir / "cellfishing/neighbors_index_100.tsv") if k == "cellfishing" else ("none", "/__nonexistent__"),
             ("npy_pair", muscle_dir / f"embeddings/mouse_human_{k}/human_clean_{k}.npy", muscle_dir / f"embeddings/mouse_human_{k}/mouse_clean_{k}.npy"),
             ("npy_pair", muscle_dir / f"embeddings/human_clean_{k}.npy", muscle_dir / f"embeddings/mouse_clean_{k}.npy"),
         ])),
        ("Arterial-Aorta", D / "Arterial-Aortia/aorta_sc.h5ad", D / "Arterial-Aortia/aorta_st.h5ad", "cell_type", "donor_id",
         lambda k: _first_existing([
             ("tsv", D / "Arterial-Aortia/cellfishing/neighbors_index_100.tsv") if k == "cellfishing" else ("none", "/__nonexistent__"),
             ("npy_pair", D / f"Arterial-Aortia/embeddings/aorta_sc_{k}.npy", D / f"Arterial-Aortia/embeddings/aorta_st_{k}.npy"),
         ])),
        ("Arterial-RCA", D / "Arterial-RCA/right_coronary_artery_sc.h5ad", D / "Arterial-RCA/right_coronary_artery_st.h5ad", "cell_type", "donor_id",
         lambda k: _first_existing([
             ("tsv", D / "Arterial-RCA/cellfishing/neighbors_index_100.tsv") if k == "cellfishing" else ("none", "/__nonexistent__"),
             ("npy_pair", D / f"Arterial-RCA/embeddings/Arterial-RCA/right_coronary_artery_sc_{k}.npy", D / f"Arterial-RCA/embeddings/Arterial-RCA/right_coronary_artery_st_{k}.npy"),
             ("npy_pair", D / f"Arterial-RCA/embeddings/right_coronary_artery_sc_{k}.npy", D / f"Arterial-RCA/embeddings/right_coronary_artery_st_{k}.npy"),
         ])),
        ("Limb-Embryo", D / "Limb-Embryo/sc_hindlimb.h5ad", D / "Limb-Embryo/st_hindlimb.h5ad", "cell_type", "donor_id",
         lambda k: _first_existing([
             ("tsv", D / "Limb-Embryo/cellfishing/neighbors_index_100.tsv") if k == "cellfishing" else ("none", "/__nonexistent__"),
             ("npy_pair", D / f"Limb-Embryo/embeddings/sc_hindlimb_{k}.npy", D / f"Limb-Embryo/embeddings/st_hindlimb_{k}.npy"),
         ])),
    ]

    for ds_name, ref_p, qry_p, ct_col, ba_col, resolver in paired_specs:
        if ds_set is not None and ds_name not in ds_set:
            continue
        if not (ref_p.exists() and qry_p.exists()):
            continue
        all_rows.extend(eval_paired_dataset(ds_name, ref_p, qry_p, resolver, ct_col, ba_col, m_set, args.backend, k=args.k))

    # Multi-tissue cross-species Tabula-Sapiens (mouse -> human, 10 tissues x 5 random splits)
    if (ds_set is None or "Tabula-Sapiens" in ds_set or "Tabula" in ds_set) and (D / "Tabula").exists():
        tab_dir = D / "Tabula"
        tissues = [
            "large_intestine", "adipose_tissue", "subcutaneous_adipose_tissue",
            "spleen", "kidney", "thymus", "lung", "liver", "skin_of_body", "trachea",
        ]
        tab_key_map = {
            "cellfishing": "cellfishing_float", "pca": "pca", "scvi": "scvi",
            "linearscvi": "linear_scvi", "cellblast": "cellblast",
            "scfoundation": "scfoundation_float", "scgpt": "scgpt_float",
            "scimilarity": "scimilarity_float", "uce": "uce_float",
            "geneformer": "geneformer_result_float", "scmulan": "scmulan_float",
            "cellplm": "cellplm_float",
        }
        for key, disp in ALL_METHODS:
            if m_set and key not in m_set and disp not in m_set:
                continue
            mtag = tab_key_map[key]
            tissue_rows = []
            for t in tissues:
                split_rows = []
                for i in range(1, 6):
                    rdir = tab_dir / f"results_{mtag}_{i}" / f"mouse_human_{t}"
                    if not (rdir / "cell_type.csv").exists() or not (rdir / "assay.csv").exists():
                        continue
                    ct_df = pd.read_csv(rdir / "cell_type.csv")
                    ba_df = pd.read_csv(rdir / "assay.csv")
                    ref_ct, ref_ba = M.load_reference_metadata(rdir / "reference_obs.csv", "cell_type", "assay")
                    qry_ct = ct_df["Query"].astype(str).to_numpy()
                    ret_ct = ct_df[[f"Result-{j}" for j in range(1, args.k + 1)]].astype(str).to_numpy()
                    ret_ba = ba_df[[f"Result-{j}" for j in range(1, args.k + 1)]].astype(str).to_numpy()
                    res = evaluate_official_metrics(qry_ct, ret_ct, ret_ba, ref_ct, ref_ba, k=args.k)
                    res["random_baseline"] = exact_random_baseline(qry_ct, ref_ct)
                    split_rows.append(res)
                if split_rows:
                    tissue_rows.append({c: float(np.mean([r[c] for r in split_rows])) for c in split_rows[0]})
            if tissue_rows:
                agg = {c: float(np.mean([r[c] for r in tissue_rows])) for c in tissue_rows[0]}
                agg["dataset"] = "Tabula-Sapiens"
                agg["method"] = disp
                all_rows.append(agg)
                print(f"  [{'Tabula-Sapiens':14s}] {disp:14s}: Acc={agg['accuracy_composite']:.4f} (Avg={agg['avg_acc']:.4f}, RB={agg['random_baseline']:.4f}) Div={agg['diversity_composite']:.4f} aNDCG={agg['alpha_ndcg']:.4f} Fair={agg['fairness_composite']:.4f}", flush=True)

    out_df = pd.DataFrame(all_rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output_csv, index=False)
    print(f"\nSaved {len(out_df)} reproduced benchmark rows -> {args.output_csv}")

    if args.verify_against and args.verify_against.exists() and len(out_df):
        ref_df = pd.read_csv(args.verify_against)
        merged = out_df.merge(ref_df, on=["dataset", "method"], how="inner", suffixes=("_repro", "_ref"))
        if len(merged):
            repro_col = "accuracy_composite_repro" if "accuracy_composite_repro" in merged.columns else "accuracy_composite"
            ref_col = next(
                (c for c in ("accuracy_composite_ref", "r2_accuracy_composite", "pdf_acc") if c in merged.columns),
                None,
            )
            if ref_col is not None:
                diff = (merged[repro_col] - merged[ref_col]).abs()
                print(f"Parity check against {args.verify_against.name} ({len(merged)} rows): max|dAcc|={diff.max():.4f}, median|dAcc|={diff.median():.4f}")


if __name__ == "__main__":
    main()
