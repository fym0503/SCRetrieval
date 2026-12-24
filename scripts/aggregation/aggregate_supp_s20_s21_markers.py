#!/usr/bin/env python3
"""Upstream aggregator for Supplementary Figures S20 & S21 (Multi-Dataset Marker Recovery).

Evaluates CellMarker 2.0 Top-100 marker Recall, Precision, and F1 from Top-50 retrieved
neighborhoods across PBMC-Ding, Pancreas, Arterial-RCA, Arterial-Aorta, and Limb-Embryo
(R2 post-fix embeddings + CellFishing.jl + random baseline), then merges 5-metric Retrieval
Accuracy from ``fig2_benchmark_8ds_12methods.csv`` -> ``supp_s20_s21_marker_recovery_postfix.csv``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from _marker_utils import (
    FM_SET, MODELS_11, batch_welch_top100, faiss_cosine_search, find_embedding,
    load_cellmarker_map, load_pancreas_markers, load_pbmc_markers, prep_norm_expr,
)


def _random_row(ds: str, n_genes: int, gt_idx_map: dict[str, np.ndarray], cts: list[str]) -> dict[str, object]:
    rng = np.random.default_rng(42)
    sc = []
    for ct in cts:
        gt = gt_idx_map[ct]
        hit = int(np.isin(rng.choice(n_genes, size=100, replace=False), gt).sum())
        rec, prec = hit / float(len(gt)), hit / 100.0
        sc.append((rec, prec, (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0))
    return {"dataset": ds, "method": "Random", "group": "Baseline", "marker_recall": round(float(np.mean([x[0] for x in sc])), 4), "marker_precision": round(float(np.mean([x[1] for x in sc])), 4), "marker_f1": round(float(np.mean([x[2] for x in sc])), 4), "n_queries": len(cts)}


def eval_multisplit(ds: str, h5: Path, splits_dir: Path, n_splits: int, ct_col: str, gene_col: str | None, emb_dir: Path, mmap: dict[str, set[str]]) -> list[dict[str, object]]:
    adata = ad.read_h5ad(h5)
    all_ct = adata.obs[ct_col if ct_col in adata.obs.columns else "cell_type"].astype(str).to_numpy()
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
        rm = np.asarray(Xr.mean(axis=0)).ravel().astype(np.float32)
        rv = np.maximum(np.asarray(Xr_sq.mean(axis=0)).ravel().astype(np.float32) - rm * rm, 0.0)
        elig = np.array([g for g in qi if all_ct[g] in gt_map], dtype=np.int32)
        if len(elig) > 200: elig = np.sort(rng.choice(elig, 200, replace=False))
        cts = [str(all_ct[g]) for g in elig]; all_cts.extend(cts)
        sdata.append((si, rmask, Xr, Xr_sq, rm, rv, elig, cts))

    rows = []
    for raw_m, disp_m in MODELS_11:
        ps = []
        for si, rmask, Xr, Xr_sq, rm, rv, elig, cts in sdata:
            ep = find_embedding(emb_dir, raw_m, si + 1)
            if ep is None or len(elig) == 0: continue
            emb = np.load(ep)
            _, I50 = faiss_cosine_search(emb[rmask], emb[elig], 50)
            B = len(elig)
            S = sp.csr_matrix((np.ones(B * 50, dtype=np.float32), (np.repeat(np.arange(B), 50), I50.ravel())), shape=(B, Xr.shape[0]))
            sc = batch_welch_top100((S @ Xr).toarray(), (S @ Xr_sq).toarray(), np.full(B, 50.0, dtype=np.float32), rm, rv, Xr.shape[0], gt_map, cts)
            ps.append(tuple(float(np.mean([x[k] for x in sc])) for k in range(3)))
        if ps:
            rows.append({"dataset": ds, "method": disp_m, "group": "FM" if disp_m in FM_SET else "TM", "marker_recall": round(float(np.mean([x[0] for x in ps])), 4), "marker_precision": round(float(np.mean([x[1] for x in ps])), 4), "marker_f1": round(float(np.mean([x[2] for x in ps])), 4), "n_queries": len(all_cts)})
    return rows + ([_random_row(ds, len(gnames), gt_map, all_cts)] if all_cts else [])


def eval_paired(ds: str, rh: Path, qh: Path, re_d: Path, qe_d: Path, mmap: dict[str, set[str]], cf_tsv: Path | None) -> list[dict[str, object]]:
    Xr, gnames = prep_norm_expr(ad.read_h5ad(rh))
    Xr_sq = Xr.copy(); Xr_sq.data **= 2
    rm = np.asarray(Xr.mean(axis=0)).ravel().astype(np.float32)
    rv = np.maximum(np.asarray(Xr_sq.mean(axis=0)).ravel().astype(np.float32) - rm * rm, 0.0)
    g2i = {g: i for i, g in enumerate(gnames)}
    gt_map = {ct: np.array([g2i[g] for g in gs if g in g2i], dtype=np.int32) for ct, gs in mmap.items()}
    gt_map = {ct: idx for ct, idx in gt_map.items() if len(idx) >= 5}
    q_ct = ad.read_h5ad(qh).obs["cell_type"].astype(str).to_numpy()
    elig = np.where(np.isin(q_ct, list(gt_map)))[0]
    if len(elig) > 300: elig = np.sort(np.random.default_rng(42).choice(elig, 300, replace=False))
    cts, B, rows = [str(q_ct[i]) for i in elig], len(elig), []

    def _score(disp_m: str, I50: np.ndarray) -> None:
        S = sp.csr_matrix((np.ones(B * 50, dtype=np.float32), (np.repeat(np.arange(B), 50), I50.ravel())), shape=(B, Xr.shape[0]))
        sc = batch_welch_top100((S @ Xr).toarray(), (S @ Xr_sq).toarray(), np.full(B, 50.0, dtype=np.float32), rm, rv, Xr.shape[0], gt_map, cts)
        rows.append({"dataset": ds, "method": disp_m, "group": "FM" if disp_m in FM_SET else "TM", "marker_recall": round(float(np.mean([x[0] for x in sc])), 4), "marker_precision": round(float(np.mean([x[1] for x in sc])), 4), "marker_f1": round(float(np.mean([x[2] for x in sc])), 4), "n_queries": B})

    for raw_m, disp_m in MODELS_11:
        rep, qep = find_embedding(re_d, raw_m, 1), find_embedding(qe_d, raw_m, 1)
        if rep and qep:
            _score(disp_m, faiss_cosine_search(np.load(rep), np.load(qep)[elig], 50)[1])
    if cf_tsv and cf_tsv.is_file():
        _score("CellFishing.jl", pd.read_csv(cf_tsv, sep="\t").iloc[:, 1:51].to_numpy(dtype=np.int32)[elig])
    return rows + [_random_row(ds, len(gnames), gt_map, cts)]


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate Supplementary Figures S20 & S21 marker recovery.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--cellmarker-human", type=Path, required=True)
    p.add_argument("--cellmarker-mouse", type=Path, required=True)
    p.add_argument("--pbmc-marker-dir", type=Path, default=None)
    p.add_argument("--fig2-csv", type=Path, default=Path("results/source_data/fig2/fig2_benchmark_8ds_12methods.csv"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    rows: list[dict[str, object]] = []
    if args.pbmc_marker_dir and (args.data_dir / "PBMC-Ding/PBMC-Ding.h5ad").is_file():
        rows += eval_multisplit("PBMC-Ding", args.data_dir / "PBMC-Ding/PBMC-Ding.h5ad", args.data_dir / "PBMC-Ding", 9, "CellType", "gene_name", args.data_dir / "PBMC-Ding/embeddings", load_pbmc_markers(args.pbmc_marker_dir))
    if (args.data_dir / "Pancreas/pancreas.h5ad").is_file():
        rows += eval_multisplit("Pancreas", args.data_dir / "Pancreas/pancreas.h5ad", args.data_dir / "Pancreas", 4, "celltype", None, args.data_dir / "Pancreas/embeddings", load_pancreas_markers(args.cellmarker_human))

    vasc = load_cellmarker_map(args.cellmarker_human, {"Endothelial": ["endothelial cell"], "VSMC": ["vascular smooth muscle cell", "smooth muscle cell"], "Fibroblast": ["fibroblast"], "Macrophage": ["macrophage"], "Lymphocyte": ["t cell", "lymphocyte"], "Pericyte": ["pericyte"], "Mesothelial": ["mesothelial cell"], "Neuron": ["neuron"]})
    limb = load_cellmarker_map(args.cellmarker_mouse, {"Chondrocyte": ["chondrocyte"], "Mesenchyme": ["mesenchymal cell"], "Myocyte": ["myocyte", "skeletal muscle cell"], "Endothelial": ["endothelial cell"], "Epithelial": ["epithelial cell"], "Macrophage": ["macrophage"], "Schwann": ["schwann cell"], "Erythrocyte": ["erythrocyte"]})
    for ds, rh, qh, re_d, qe_d, mp, cf in [
        ("Arterial-RCA", "Arterial-RCA/rca_sc.h5ad", "Arterial-RCA/rca_st.h5ad", "Arterial-RCA/embeddings/sc", "Arterial-RCA/embeddings/st", vasc, "Arterial-RCA/cellfishing/st_sc/neighbors_index_100.tsv"),
        ("Arterial-Aorta", "Arterial-Aortia/aorta_sc.h5ad", "Arterial-Aortia/aorta_st.h5ad", "Arterial-Aortia/embeddings/sc", "Arterial-Aortia/embeddings/st", vasc, "Arterial-Aortia/cellfishing/st_sc/neighbors_index_100.tsv"),
        ("Limb-Embryo", "Limb-Embryo/sc_hindlimb.h5ad", "Limb-Embryo/st_hindlimb.h5ad", "Limb-Embryo/embeddings/sc", "Limb-Embryo/embeddings/st", limb, "Limb-Embryo/cellfishing/st_sc/neighbors_index_100.tsv"),
    ]:
        if (args.data_dir / rh).is_file() and (args.data_dir / qh).is_file():
            rows += eval_paired(ds, args.data_dir / rh, args.data_dir / qh, args.data_dir / re_d, args.data_dir / qe_d, mp, args.data_dir / cf)

    df = pd.DataFrame(rows)
    if args.fig2_csv.is_file() and not df.empty:
        f2 = pd.read_csv(args.fig2_csv)[["dataset", "method", "accuracy_composite"]].rename(columns={"accuracy_composite": "retrieval_accuracy"})
        df = df.merge(f2, on=["dataset", "method"], how="left")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Wrote {args.output} ({len(df)} rows)")


if __name__ == "__main__":
    main()
