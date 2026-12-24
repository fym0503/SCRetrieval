#!/usr/bin/env python3
"""Upstream aggregation CLI for Supplementary Figures S20 & S21 (Multi-Dataset Marker Recovery).

Evaluates CellMarker 2.0 Top-100 marker Recall, Precision, and F1 from Top-50 retrieved
neighborhoods across all five benchmarks shown in S20/S21 (PBMC-Ding, Pancreas,
Arterial-RCA, Arterial-Aorta, and Limb-Embryo) using R2 Major Comment #2 post-fix
embeddings and CellFishing.jl neighbors, adds a 100-gene random baseline per dataset, and
merges with 5-metric Retrieval Accuracy from ``fig2_benchmark_8ds_12methods.csv`` ->
``supp_s20_s21_marker_recovery_postfix.csv``.

Usage:
    python scripts/aggregation/aggregate_supp_s20_s21_markers.py \
        --data-dir ./data \
        --cellmarker-human data/annotations/Cell_marker_Human.xlsx \
        --cellmarker-mouse data/annotations/Cell_marker_Mouse.xlsx \
        --pbmc-marker-dir results/deg/marker_annotations \
        --fig2-csv results/source_data/fig2/fig2_benchmark_8ds_12methods.csv \
        --output results/source_data/supp/supp_s20_s21_marker_recovery_postfix.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from aggregate_supp_s15_s19_markers import (
    MODELS_11,
    batch_welch_top100,
    faiss_cosine_search,
    find_embedding,
    load_pancreas_markers,
    load_pbmc_markers,
    prep_norm_expr,
)

FM_SET = {"SCimilarity", "scFoundation", "UCE", "scGPT", "scMuLan", "CellPLM", "Geneformer"}


def load_cellmarker_map(xlsx_path: Path, alias_map: dict[str, list[str]]) -> dict[str, set[str]]:
    cm = pd.read_excel(xlsx_path)
    cmn = cm[cm["cell_type"] == "Normal cell"].copy()
    cmn["cnl"] = cmn["cell_name"].astype(str).str.lower().str.strip()
    cmn["sym"] = cmn["Symbol"].astype(str).str.upper().str.strip()
    by_norm = cmn.groupby("cnl")["sym"].apply(set).to_dict()

    cm["cnl"] = cm["cell_name"].astype(str).str.lower().str.strip()
    cm["sym"] = cm["Symbol"].astype(str).str.upper().str.strip()
    by_all = cm.groupby("cnl")["sym"].apply(set).to_dict()

    out: dict[str, set[str]] = {}
    for ct, aliases in alias_map.items():
        gs: set[str] = set()
        for al in aliases:
            if al in by_norm:
                gs |= by_norm[al]
        if len(gs) < 5:
            for al in aliases:
                if al in by_all:
                    gs |= by_all[al]
        if len(gs) >= 5:
            out[ct] = gs
    return out


def _random_baseline_row(
    ds_name: str, n_genes: int, gt_idx_map: dict[str, np.ndarray], eval_cts: list[str], seed: int = 42
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    rand_sc = []
    for ct in eval_cts:
        gt_idx = gt_idx_map[ct]
        r100 = rng.choice(n_genes, size=100, replace=False)
        hit = int(np.isin(r100, gt_idx).sum())
        rec = hit / float(len(gt_idx))
        prec = hit / 100.0
        f1 = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0
        rand_sc.append((rec, prec, f1))
    return {
        "dataset": ds_name, "method": "Random", "group": "Baseline",
        "marker_recall": round(float(np.mean([x[0] for x in rand_sc])), 4),
        "marker_precision": round(float(np.mean([x[1] for x in rand_sc])), 4),
        "marker_f1": round(float(np.mean([x[2] for x in rand_sc])), 4),
        "n_queries": len(eval_cts),
    }


def eval_multisplit_dataset(
    ds_name: str,
    h5ad_path: Path,
    splits_dir: Path,
    n_splits: int,
    ct_col: str,
    gene_col: str | None,
    emb_dir: Path,
    marker_map: dict[str, set[str]],
    max_per_split: int = 200,
) -> list[dict[str, object]]:
    adata = ad.read_h5ad(h5ad_path)
    cc = ct_col if ct_col in adata.obs.columns else "cell_type"
    all_ct = adata.obs[cc].astype(str).to_numpy()
    X_norm, gnames = prep_norm_expr(adata, gene_col=gene_col)
    X_sq = X_norm.copy()
    X_sq.data = X_sq.data ** 2
    g_to_i = {g: i for i, g in enumerate(gnames)}
    gt_idx_map = {ct: np.array([g_to_i[g] for g in gs if g in g_to_i], dtype=np.int32) for ct, gs in marker_map.items()}
    gt_idx_map = {ct: idx for ct, idx in gt_idx_map.items() if len(idx) >= 5}

    rng = np.random.default_rng(42)
    split_data = []
    all_eval_cts: list[str] = []
    for si in range(n_splits):
        qi = np.load(splits_dir / f"split_{si + 1}_query_index_method.npy")
        rmask = np.ones(len(all_ct), dtype=bool)
        rmask[qi] = False
        Xr, Xr_sq = X_norm[rmask], X_sq[rmask]
        n_ref = Xr.shape[0]
        rm = np.asarray(Xr.mean(axis=0)).ravel().astype(np.float32)
        rv = np.maximum(np.asarray(Xr_sq.mean(axis=0)).ravel().astype(np.float32) - rm * rm, 0.0)
        elig = np.array([g for g in qi if all_ct[g] in gt_idx_map], dtype=np.int32)
        if len(elig) > max_per_split:
            elig = np.sort(rng.choice(elig, size=max_per_split, replace=False))
        cts = [str(all_ct[g]) for g in elig]
        all_eval_cts.extend(cts)
        split_data.append((si, rmask, Xr, Xr_sq, rm, rv, n_ref, elig, cts))

    rows: list[dict[str, object]] = []
    for raw_m, disp_m in MODELS_11:
        per_split = []
        for si, rmask, Xr, Xr_sq, rm, rv, n_ref, elig, cts in split_data:
            ep = find_embedding(emb_dir, raw_m, si + 1)
            if ep is None or len(elig) == 0:
                continue
            emb = np.load(ep)
            _, I50 = faiss_cosine_search(emb[rmask], emb[elig], 50)
            B = len(elig)
            S = sp.csr_matrix(
                (np.ones(B * 50, dtype=np.float32), (np.repeat(np.arange(B, dtype=np.int32), 50), I50.ravel())),
                shape=(B, n_ref),
            )
            sc = batch_welch_top100((S @ Xr).toarray(), (S @ Xr_sq).toarray(), np.full(B, 50.0, dtype=np.float32), rm, rv, n_ref, gt_idx_map, cts)
            per_split.append((float(np.mean([x[0] for x in sc])), float(np.mean([x[1] for x in sc])), float(np.mean([x[2] for x in sc]))))
        if per_split:
            rows.append({
                "dataset": ds_name, "method": disp_m, "group": "FM" if disp_m in FM_SET else "TM",
                "marker_recall": round(float(np.mean([x[0] for x in per_split])), 4),
                "marker_precision": round(float(np.mean([x[1] for x in per_split])), 4),
                "marker_f1": round(float(np.mean([x[2] for x in per_split])), 4),
                "n_queries": len(all_eval_cts),
            })
    if all_eval_cts:
        rows.append(_random_baseline_row(ds_name, len(gnames), gt_idx_map, all_eval_cts))
    return rows


def eval_paired_dataset(
    ds_name: str,
    ref_h5ad: Path,
    qry_h5ad: Path,
    ct_col: str,
    ref_emb_dir: Path,
    qry_emb_dir: Path,
    marker_map: dict[str, set[str]],
    cellfishing_idx_tsv: Path | None = None,
    max_queries: int = 300,
) -> list[dict[str, object]]:
    ref_ad = ad.read_h5ad(ref_h5ad)
    qry_ad = ad.read_h5ad(qry_h5ad)
    Xr, gnames = prep_norm_expr(ref_ad)
    Xr_sq = Xr.copy()
    Xr_sq.data = Xr_sq.data ** 2
    n_ref = Xr.shape[0]
    rm = np.asarray(Xr.mean(axis=0)).ravel().astype(np.float32)
    rv = np.maximum(np.asarray(Xr_sq.mean(axis=0)).ravel().astype(np.float32) - rm * rm, 0.0)

    g_to_i = {g: i for i, g in enumerate(gnames)}
    gt_idx_map = {ct: np.array([g_to_i[g] for g in gs if g in g_to_i], dtype=np.int32) for ct, gs in marker_map.items()}
    gt_idx_map = {ct: idx for ct, idx in gt_idx_map.items() if len(idx) >= 5}

    qry_ct = qry_ad.obs[ct_col].astype(str).to_numpy()
    elig = np.where(np.isin(qry_ct, list(gt_idx_map.keys())))[0]
    rng = np.random.default_rng(42)
    if len(elig) > max_queries:
        elig = np.sort(rng.choice(elig, size=max_queries, replace=False))
    eval_cts = [str(qry_ct[i]) for i in elig]
    rows: list[dict[str, object]] = []

    for raw_m, disp_m in MODELS_11:
        rep = find_embedding(ref_emb_dir, raw_m, 1)
        qep = find_embedding(qry_emb_dir, raw_m, 1)
        if rep is None or qep is None:
            continue
        _, I50 = faiss_cosine_search(np.load(rep), np.load(qep)[elig], 50)
        B = len(elig)
        S = sp.csr_matrix(
            (np.ones(B * 50, dtype=np.float32), (np.repeat(np.arange(B, dtype=np.int32), 50), I50.ravel())),
            shape=(B, n_ref),
        )
        sc = batch_welch_top100((S @ Xr).toarray(), (S @ Xr_sq).toarray(), np.full(B, 50.0, dtype=np.float32), rm, rv, n_ref, gt_idx_map, eval_cts)
        rows.append({
            "dataset": ds_name, "method": disp_m, "group": "FM" if disp_m in FM_SET else "TM",
            "marker_recall": round(float(np.mean([x[0] for x in sc])), 4),
            "marker_precision": round(float(np.mean([x[1] for x in sc])), 4),
            "marker_f1": round(float(np.mean([x[2] for x in sc])), 4),
            "n_queries": B,
        })

    if cellfishing_idx_tsv is not None and cellfishing_idx_tsv.is_file():
        I_cf = pd.read_csv(cellfishing_idx_tsv, sep="\t").iloc[:, 1:51].to_numpy(dtype=np.int32)[elig]
        B = len(elig)
        S = sp.csr_matrix(
            (np.ones(B * 50, dtype=np.float32), (np.repeat(np.arange(B, dtype=np.int32), 50), I_cf.ravel())),
            shape=(B, n_ref),
        )
        sc = batch_welch_top100((S @ Xr).toarray(), (S @ Xr_sq).toarray(), np.full(B, 50.0, dtype=np.float32), rm, rv, n_ref, gt_idx_map, eval_cts)
        rows.append({
            "dataset": ds_name, "method": "CellFishing.jl", "group": "TM",
            "marker_recall": round(float(np.mean([x[0] for x in sc])), 4),
            "marker_precision": round(float(np.mean([x[1] for x in sc])), 4),
            "marker_f1": round(float(np.mean([x[2] for x in sc])), 4),
            "n_queries": B,
        })

    rows.append(_random_baseline_row(ds_name, len(gnames), gt_idx_map, eval_cts))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate S20 & S21 multi-dataset marker recovery.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Root benchmark data directory")
    parser.add_argument("--cellmarker-human", type=Path, required=True, help="CellMarker 2.0 Human Excel file")
    parser.add_argument("--cellmarker-mouse", type=Path, required=True, help="CellMarker 2.0 Mouse Excel file")
    parser.add_argument("--pbmc-marker-dir", type=Path, default=None, help="Optional PBMC marker_annotations directory")
    parser.add_argument("--fig2-csv", type=Path, default=Path("results/source_data/fig2/fig2_benchmark_8ds_12methods.csv"))
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path (supp_s20_s21_marker_recovery_postfix.csv)")
    args = parser.parse_args()

    all_rows: list[dict[str, object]] = []

    # 1. PBMC-Ding & Pancreas multi-split benchmarks
    if args.pbmc_marker_dir and (args.data_dir / "PBMC-Ding" / "PBMC-Ding.h5ad").is_file():
        all_rows.extend(eval_multisplit_dataset(
            "PBMC-Ding", args.data_dir / "PBMC-Ding" / "PBMC-Ding.h5ad", args.data_dir / "PBMC-Ding", 9,
            "CellType", "gene_name", args.data_dir / "PBMC-Ding" / "embeddings", load_pbmc_markers(args.pbmc_marker_dir),
        ))
    if (args.data_dir / "Pancreas" / "pancreas.h5ad").is_file():
        all_rows.extend(eval_multisplit_dataset(
            "Pancreas", args.data_dir / "Pancreas" / "pancreas.h5ad", args.data_dir / "Pancreas", 4,
            "celltype", None, args.data_dir / "Pancreas" / "embeddings", load_pancreas_markers(args.cellmarker_human),
        ))

    # 2. Paired cross-technology datasets (Arterial-RCA, Arterial-Aorta, Limb-Embryo)
    vascular_aliases = {
        "Endothelial": ["endothelial cell"], "VSMC": ["vascular smooth muscle cell", "smooth muscle cell"],
        "Fibroblast": ["fibroblast"], "Macrophage": ["macrophage"], "Lymphocyte": ["t cell", "lymphocyte"],
        "Pericyte": ["pericyte"], "Mesothelial": ["mesothelial cell"], "Neuron": ["neuron"],
    }
    limb_aliases = {
        "Chondrocyte": ["chondrocyte"], "Mesenchyme": ["mesenchymal cell"], "Myocyte": ["myocyte", "skeletal muscle cell"],
        "Endothelial": ["endothelial cell"], "Epithelial": ["epithelial cell"], "Macrophage": ["macrophage"],
        "Schwann": ["schwann cell"], "Erythrocyte": ["erythrocyte"],
    }
    hm_vasc = load_cellmarker_map(args.cellmarker_human, vascular_aliases)
    mm_limb = load_cellmarker_map(args.cellmarker_mouse, limb_aliases)

    paired_specs = [
        ("Arterial-RCA", "Arterial-RCA/rca_sc.h5ad", "Arterial-RCA/rca_st.h5ad", "cell_type", "Arterial-RCA/embeddings/sc", "Arterial-RCA/embeddings/st", hm_vasc, "Arterial-RCA/cellfishing/st_sc/neighbors_index_100.tsv"),
        ("Arterial-Aorta", "Arterial-Aortia/aorta_sc.h5ad", "Arterial-Aortia/aorta_st.h5ad", "cell_type", "Arterial-Aortia/embeddings/sc", "Arterial-Aortia/embeddings/st", hm_vasc, "Arterial-Aortia/cellfishing/st_sc/neighbors_index_100.tsv"),
        ("Limb-Embryo", "Limb-Embryo/sc_hindlimb.h5ad", "Limb-Embryo/st_hindlimb.h5ad", "cell_type", "Limb-Embryo/embeddings/sc", "Limb-Embryo/embeddings/st", mm_limb, "Limb-Embryo/cellfishing/st_sc/neighbors_index_100.tsv"),
    ]
    for ds, rh, qh, ct_col, re_d, qe_d, mmap, cf_rel in paired_specs:
        if (args.data_dir / rh).is_file() and (args.data_dir / qh).is_file():
            all_rows.extend(eval_paired_dataset(ds, args.data_dir / rh, args.data_dir / qh, ct_col, args.data_dir / re_d, args.data_dir / qe_d, mmap, args.data_dir / cf_rel))

    df = pd.DataFrame(all_rows)
    if args.fig2_csv.is_file() and not df.empty:
        f2 = pd.read_csv(args.fig2_csv)[["dataset", "method", "accuracy_composite"]].rename(columns={"accuracy_composite": "retrieval_accuracy"})
        df = df.merge(f2, on=["dataset", "method"], how="left")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote S20/S21 marker recovery table ({len(df)} rows) -> {args.output}")


if __name__ == "__main__":
    main()
