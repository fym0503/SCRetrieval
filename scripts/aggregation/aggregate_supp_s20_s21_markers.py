#!/usr/bin/env python3
"""Upstream aggregator for Supplementary Figures S20 & S21 (Multi-Dataset Marker Recovery).

Evaluates CellMarker 2.0 Top-100 marker Recall, Precision, and F1 from Top-50 retrieved
neighborhoods across PBMC-Ding, Pancreas, Arterial-RCA, Arterial-Aorta, and Limb-Embryo
using the exact Scanpy Wilcoxon rank-sum + BH-FDR < 0.05 engine by default (``--deg-method
wilcoxon``; optional fast ``--deg-method welch``), handles both integer indices and string
barcodes for CellFishing.jl TSVs, and merges 5-metric Retrieval Accuracy from
``fig2_benchmark_8ds_12methods.csv`` -> ``supp_s20_s21_marker_recovery_postfix.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from _marker_utils import (
    FM_SET, MODELS_11, batch_welch_top100, batch_wilcoxon_variable_k,
    faiss_cosine_search, find_embedding, load_cellfishing_neighbors,
    load_cellmarker_map, load_pancreas_markers, load_pbmc_markers,
    precompute_wilcoxon_ranks, prep_norm_expr,
)


def _first_existing(*paths: Path) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def _random_row(ds: str, n_genes: int, gt_idx_map: dict[str, np.ndarray], cts: list[str]) -> dict[str, object]:
    rng = np.random.default_rng(42)
    sc = []
    for ct in cts:
        gt = gt_idx_map[ct]
        hit = int(np.isin(rng.choice(n_genes, size=100, replace=False), gt).sum())
        rec, prec = hit / float(len(gt)), hit / 100.0
        sc.append((rec, prec, (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0))
    return {
        "dataset": ds,
        "method": "Random",
        "group": "Baseline",
        "marker_recall": round(float(np.mean([x[0] for x in sc])), 6),
        "marker_precision": round(float(np.mean([x[1] for x in sc])), 6),
        "marker_f1": round(float(np.mean([x[2] for x in sc])), 6),
        "n_queries": len(cts),
    }


def eval_multisplit(
    ds: str,
    h5: Path,
    splits_dir: Path,
    n_splits: int,
    ct_col: str,
    gene_col: str | None,
    emb_dir: Path,
    mmap: dict[str, set[str]],
    deg_method: str = "wilcoxon",
    cf_dir: Path | None = None,
) -> list[dict[str, object]]:
    adata = ad.read_h5ad(h5)
    all_ct = adata.obs[ct_col if ct_col in adata.obs.columns else "cell_type"].astype(str).to_numpy()
    all_bc = adata.obs_names.astype(str).to_numpy()
    X, gnames = prep_norm_expr(adata, gene_col=gene_col)
    X_sq = X.copy(); X_sq.data **= 2
    g2i = {g: i for i, g in enumerate(gnames)}
    gt_map = {ct: np.array([g2i[g] for g in gs if g in g2i], dtype=np.int32) for ct, gs in mmap.items()}
    gt_map = {ct: idx for ct, idx in gt_map.items() if len(idx) >= 5}

    rng, sdata, all_cts = np.random.default_rng(42), [], []
    for si in range(n_splits):
        qi = np.load(splits_dir / f"split_{si + 1}_query_index_method.npy")
        rmask = np.ones(len(all_ct), dtype=bool); rmask[qi] = False
        Xr, Xr_sq = X[rmask], X_sq[rmask]
        ranks, tie_corr = precompute_wilcoxon_ranks(Xr) if deg_method == "wilcoxon" else (None, None)
        rm = np.asarray(Xr.mean(axis=0)).ravel().astype(np.float32)
        rv = np.maximum(np.asarray(Xr_sq.mean(axis=0)).ravel().astype(np.float32) - rm * rm, 0.0)
        elig_local = np.array([li for li, g in enumerate(qi) if all_ct[g] in gt_map], dtype=np.int32)
        if len(elig_local) > 200:
            elig_local = np.sort(rng.choice(elig_local, 200, replace=False))
        elig = qi[elig_local]
        cts = [str(all_ct[g]) for g in elig]; all_cts.extend(cts)
        sdata.append((si, rmask, Xr, Xr_sq, ranks, tie_corr, rm, rv, qi, elig_local, elig, all_bc[rmask], cts))

    def _score_split(I50: np.ndarray, Xr, Xr_sq, ranks, tie_corr, rm, rv, cts):
        B = len(cts)
        if deg_method == "wilcoxon":
            sc = batch_wilcoxon_variable_k([I50[j, :50] for j in range(B)], ranks, tie_corr, gt_map, cts)
        else:
            S = sp.csr_matrix((np.ones(B * 50, dtype=np.float32), (np.repeat(np.arange(B), 50), I50.ravel())), shape=(B, Xr.shape[0]))
            sc = batch_welch_top100((S @ Xr).toarray(), (S @ Xr_sq).toarray(), np.full(B, 50.0, dtype=np.float32), rm, rv, Xr.shape[0], gt_map, cts)
        return tuple(float(np.mean([x[k] for x in sc])) for k in range(3))

    rows = []
    for raw_m, disp_m in MODELS_11:
        ps = []
        for si, rmask, Xr, Xr_sq, ranks, tie_corr, rm, rv, _qi, _el, elig, _rbc, cts in sdata:
            ep = find_embedding(emb_dir, raw_m, si + 1)
            if ep is None or len(elig) == 0:
                continue
            emb = np.load(ep)
            _, I50 = faiss_cosine_search(emb[rmask], emb[elig], 50)
            ps.append(_score_split(I50, Xr, Xr_sq, ranks, tie_corr, rm, rv, cts))
        if ps:
            rows.append({
                "dataset": ds, "method": disp_m, "group": "FM" if disp_m in FM_SET else "TM",
                "marker_recall": round(float(np.mean([x[0] for x in ps])), 6),
                "marker_precision": round(float(np.mean([x[1] for x in ps])), 6),
                "marker_f1": round(float(np.mean([x[2] for x in ps])), 6),
                "n_queries": len(all_cts),
            })

    if cf_dir and cf_dir.is_dir():
        ps_cf = []
        for si, rmask, Xr, Xr_sq, ranks, tie_corr, rm, rv, qi, elig_local, elig, ref_bc, cts in sdata:
            cf_tsv = _first_existing(
                cf_dir / f"split_{si + 1}" / "neighbors_index_100.tsv",
                cf_dir / f"neighbors_index_100_split_{si + 1}.tsv",
                cf_dir / f"pan_s{si + 1}_idx.tsv",
            )
            if cf_tsv is None or len(elig) == 0:
                continue
            I50_all = load_cellfishing_neighbors(cf_tsv, ref_barcodes=ref_bc, k=50, query_barcodes=all_bc[qi])
            I50 = I50_all[elig_local] if len(I50_all) == len(qi) else I50_all[: len(elig)]
            ps_cf.append(_score_split(I50, Xr, Xr_sq, ranks, tie_corr, rm, rv, cts))
        if ps_cf:
            rows.append({
                "dataset": ds, "method": "CellFishing.jl", "group": "TM",
                "marker_recall": round(float(np.mean([x[0] for x in ps_cf])), 6),
                "marker_precision": round(float(np.mean([x[1] for x in ps_cf])), 6),
                "marker_f1": round(float(np.mean([x[2] for x in ps_cf])), 6),
                "n_queries": len(all_cts),
            })

    return rows + ([_random_row(ds, len(gnames), gt_map, all_cts)] if all_cts else [])


def eval_paired(
    ds: str,
    rh: Path,
    qh: Path,
    emb_root: Path,
    re_d: Path,
    qe_d: Path,
    mmap: dict[str, set[str]],
    cf_tsv: Path | None,
    deg_method: str = "wilcoxon",
) -> list[dict[str, object]]:
    ref_ad = ad.read_h5ad(rh)
    qry_ad = ad.read_h5ad(qh)
    ref_bc = ref_ad.obs_names.astype(str).to_numpy()
    qry_bc = qry_ad.obs_names.astype(str).to_numpy()
    Xr, gnames = prep_norm_expr(ref_ad)
    Xr_sq = Xr.copy(); Xr_sq.data **= 2
    ranks, tie_corr = precompute_wilcoxon_ranks(Xr) if deg_method == "wilcoxon" else (None, None)
    rm = np.asarray(Xr.mean(axis=0)).ravel().astype(np.float32)
    rv = np.maximum(np.asarray(Xr_sq.mean(axis=0)).ravel().astype(np.float32) - rm * rm, 0.0)
    g2i = {g: i for i, g in enumerate(gnames)}
    gt_map = {ct: np.array([g2i[g] for g in gs if g in g2i], dtype=np.int32) for ct, gs in mmap.items()}
    gt_map = {ct: idx for ct, idx in gt_map.items() if len(idx) >= 5}
    q_ct = qry_ad.obs["cell_type"].astype(str).to_numpy()
    elig = np.where(np.isin(q_ct, list(gt_map)))[0]
    if len(elig) > 300:
        elig = np.sort(np.random.default_rng(42).choice(elig, 300, replace=False))
    cts, B, rows = [str(q_ct[i]) for i in elig], len(elig), []

    def _score(disp_m: str, I50: np.ndarray) -> None:
        if deg_method == "wilcoxon":
            sc = batch_wilcoxon_variable_k([I50[j, :50] for j in range(B)], ranks, tie_corr, gt_map, cts)
        else:
            S = sp.csr_matrix((np.ones(B * 50, dtype=np.float32), (np.repeat(np.arange(B), 50), I50.ravel())), shape=(B, Xr.shape[0]))
            sc = batch_welch_top100((S @ Xr).toarray(), (S @ Xr_sq).toarray(), np.full(B, 50.0, dtype=np.float32), rm, rv, Xr.shape[0], gt_map, cts)
        rows.append({
            "dataset": ds, "method": disp_m, "group": "FM" if disp_m in FM_SET else "TM",
            "marker_recall": round(float(np.mean([x[0] for x in sc])), 6),
            "marker_precision": round(float(np.mean([x[1] for x in sc])), 6),
            "marker_f1": round(float(np.mean([x[2] for x in sc])), 6),
            "n_queries": B,
        })

    for raw_m, disp_m in MODELS_11:
        rep = find_embedding(re_d, raw_m, 1, role="sc") or find_embedding(emb_root, raw_m, 1, role="sc")
        qep = find_embedding(qe_d, raw_m, 1, role="st") or find_embedding(emb_root, raw_m, 1, role="st")
        if rep and qep:
            _score(disp_m, faiss_cosine_search(np.load(rep), np.load(qep)[elig], 50)[1])
    if cf_tsv and cf_tsv.is_file():
        I50_cf = load_cellfishing_neighbors(cf_tsv, ref_barcodes=ref_bc, k=50, query_barcodes=qry_bc)
        _score("CellFishing.jl", I50_cf[elig])
    return rows + [_random_row(ds, len(gnames), gt_map, cts)]


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate Supplementary Figures S20 & S21 marker recovery.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cellmarker-human", type=Path, required=True)
    p.add_argument("--cellmarker-mouse", type=Path, required=True)
    p.add_argument("--pbmc-marker-dir", type=Path, default=None)
    p.add_argument("--deg-method", choices=["wilcoxon", "welch"], default="wilcoxon",
                   help="DEG engine (default: exact Scanpy Wilcoxon + BH-FDR < 0.05 matching R1/R2)")
    p.add_argument("--fig2-csv", type=Path, default=Path("results/source_data/fig2/fig2_benchmark_8ds_12methods.csv"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    rows: list[dict[str, object]] = []
    if args.pbmc_marker_dir and (args.data_dir / "PBMC-Ding/PBMC-Ding.h5ad").is_file():
        rows += eval_multisplit(
            "PBMC-Ding", args.data_dir / "PBMC-Ding/PBMC-Ding.h5ad", args.data_dir / "PBMC-Ding", 9,
            "CellType", "gene_name", args.data_dir / "PBMC-Ding/embeddings",
            load_pbmc_markers(args.pbmc_marker_dir), deg_method=args.deg_method,
            cf_dir=args.data_dir / "PBMC-Ding/cellfishing",
        )
    if (args.data_dir / "Pancreas/pancreas.h5ad").is_file():
        rows += eval_multisplit(
            "Pancreas", args.data_dir / "Pancreas/pancreas.h5ad", args.data_dir / "Pancreas", 4,
            "celltype", None, args.data_dir / "Pancreas/embeddings",
            load_pancreas_markers(args.cellmarker_human), deg_method=args.deg_method,
            cf_dir=args.data_dir / "Pancreas/cellfishing",
        )

    vasc = load_cellmarker_map(args.cellmarker_human, {
        "Endothelial": ["endothelial cell"], "VSMC": ["vascular smooth muscle cell", "smooth muscle cell"],
        "Fibroblast": ["fibroblast"], "Macrophage": ["macrophage"],
        "Lymphocyte": ["t cell", "lymphocyte"], "Pericyte": ["pericyte"],
        "Mesothelial": ["mesothelial cell"], "Neuron": ["neuron"],
    })
    limb = load_cellmarker_map(args.cellmarker_mouse, {
        "Chondrocyte": ["chondrocyte"], "Mesenchyme": ["mesenchymal cell"],
        "Myocyte": ["myocyte", "skeletal muscle cell"], "Endothelial": ["endothelial cell"],
        "Epithelial": ["epithelial cell"], "Macrophage": ["macrophage"],
        "Schwann": ["schwann cell"], "Erythrocyte": ["erythrocyte"],
    })
    paired_specs = [
        ("Arterial-RCA", ["Arterial-RCA"], ["right_coronary_artery_sc.h5ad", "rca_sc.h5ad"], ["right_coronary_artery_st.h5ad", "rca_st.h5ad"], vasc),
        ("Arterial-Aorta", ["Arterial-Aorta", "Arterial-Aortia"], ["aorta_sc.h5ad"], ["aorta_st.h5ad"], vasc),
        ("Limb-Embryo", ["Limb-Embryo"], ["sc_hindlimb.h5ad", "sc.h5ad"], ["st_hindlimb.h5ad", "st.h5ad"], limb),
    ]
    for ds, dir_cands, sc_cands, st_cands, mp in paired_specs:
        droot = _first_existing(*(args.data_dir / d for d in dir_cands))
        if droot is None:
            continue
        rh = _first_existing(*(droot / f for f in sc_cands))
        qh = _first_existing(*(droot / f for f in st_cands))
        if rh is None or qh is None:
            continue
        cf = _first_existing(
            droot / "cellfishing/neighbors_index_100.tsv",
            droot / "cellfishing/st_sc/neighbors_index_100.tsv",
        )
        rows += eval_paired(
            ds, rh, qh, droot / "embeddings", droot / "embeddings/sc", droot / "embeddings/st",
            mp, cf, deg_method=args.deg_method,
        )

    df = pd.DataFrame(rows)
    if args.fig2_csv.is_file() and not df.empty:
        f2 = pd.read_csv(args.fig2_csv)[["dataset", "method", "accuracy_composite"]].rename(columns={"accuracy_composite": "retrieval_accuracy"})
        df = df.merge(f2, on=["dataset", "method"], how="left")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {args.output} ({len(df)} rows, deg_method={args.deg_method})")


if __name__ == "__main__":
    main()
