#!/usr/bin/env python3
"""Upstream aggregator for Supplementary Figure S15 (Limited Query Size & Cell-Type Diversity).

Compares Fixed Top-50 retrieval vs. query-pool Leiden clustering (``resolution=1.0``,
``seed=0``, ``k=min(15, N-1)`` Euclidean kNN on L2-normalized embeddings) across 11 models
on PBMC-Ding (9 splits) and Pancreas (4 splits), writing:
  - ``supp_s15_query_size.csv`` (pool sizes N in {5, 10, 20, 50, 100, 200})
  - ``supp_s15_celltype_div.csv`` (200-cell pools with 1 to 4 cell types)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import igraph as ig
import leidenalg
import numpy as np
import pandas as pd
import scipy.sparse as sp

from _marker_utils import (
    MODELS_11, batch_welch_top100, batch_wilcoxon_variable_k,
    faiss_cosine_search, find_embedding, load_pancreas_markers,
    load_pbmc_markers, precompute_wilcoxon_ranks, prep_norm_expr,
)

POOL_SIZES = [5, 10, 20, 50, 100, 200]
CT_COUNTS = [1, 2, 3, 4]


def eval_leiden_pool(
    X_pool: sp.csr_matrix, X_pool_sq: sp.csr_matrix, emb_pool: np.ndarray,
    ct_pool: np.ndarray, target_idx: np.ndarray, gt_idx_map: dict[str, np.ndarray],
) -> list[tuple[float, float, float]]:
    N = len(emb_pool)
    if N < 3:
        return [(0.0, 0.0, 0.0) for _ in target_idx]
    E = np.ascontiguousarray(emb_pool, dtype=np.float32)
    E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    k = min(15, N - 1)
    dist = np.sqrt(np.maximum(2.0 - 2.0 * np.clip(E @ E.T, -1.0, 1.0), 0.0))
    np.fill_diagonal(dist, np.inf)
    edges = {(min(i, int(j)), max(i, int(j))) for i in range(N) for j in np.argpartition(dist[i], k)[:k]}
    labels = np.array(leidenalg.find_partition(ig.Graph(n=N, edges=list(edges)), leidenalg.RBConfigurationVertexPartition, resolution_parameter=1.0, seed=0).membership)
    uniq_c = np.unique(labels)
    if len(uniq_c) < 2:
        return [(0.0, 0.0, 0.0) for _ in target_idx]

    sum_all = np.asarray(X_pool.sum(axis=0)).ravel().astype(np.float32)
    sq_all = np.asarray(X_pool_sq.sum(axis=0)).ravel().astype(np.float32)
    c_to_r = {int(c): r for r, c in enumerate(uniq_c)}
    rows = np.array([c_to_r[int(l)] for l in labels], dtype=np.int32)
    ind = sp.csr_matrix((np.ones(N, dtype=np.float32), (rows, np.arange(N, dtype=np.int32))), shape=(len(uniq_c), N))
    csum, csq = (ind @ X_pool).toarray(), (ind @ X_pool_sq).toarray()
    counts = np.bincount(rows, minlength=len(uniq_c)).astype(np.float32)

    top100_by_c: dict[int, np.ndarray] = {}
    for r, c in enumerate(uniq_c):
        nc, nb = float(counts[r]), float(N - counts[r])
        if nc >= 1 and nb >= 1:
            m1, v1 = csum[r] / nc, np.maximum(csq[r] / nc - (csum[r] / nc) ** 2, 0.0)
            m2, v2 = (sum_all - csum[r]) / nb, np.maximum((sq_all - csq[r]) / nb - ((sum_all - csum[r]) / nb) ** 2, 0.0)
            top100_by_c[int(c)] = np.argpartition((m1 - m2) / np.sqrt(v1 / nc + v2 / nb + 1e-8), -100)[-100:]

    out = []
    for li in target_idx:
        gt_idx, top100 = gt_idx_map.get(str(ct_pool[li])), top100_by_c.get(int(labels[li]))
        if gt_idx is None or top100 is None:
            out.append((0.0, 0.0, 0.0))
        else:
            hit = int(np.isin(top100, gt_idx).sum())
            rec, prec = hit / float(len(gt_idx)), hit / 100.0
            out.append((rec, prec, (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0))
    return out


def run_dataset(ds_name: str, h5_path: Path, splits_dir: Path, emb_dir: Path, ct_col: str, gene_col: str | None, n_splits: int, raw_mmap: dict[str, set[str]], n_reps: int = 6, deg_method: str = "wilcoxon"):
    adata = ad.read_h5ad(h5_path)
    cc = ct_col if ct_col in adata.obs.columns else "cell_type"
    all_ct = adata.obs[cc].astype(str).to_numpy()
    X_norm, gnames = prep_norm_expr(adata, gene_col=gene_col)
    X_sq = X_norm.copy(); X_sq.data **= 2
    g_to_i = {g: i for i, g in enumerate(gnames)}
    gt_idx_map = {ct: np.array([g_to_i[g] for g in gs if g in g_to_i], dtype=np.int32) for ct, gs in raw_mmap.items()}
    gt_idx_map = {ct: idx for ct, idx in gt_idx_map.items() if len(idx) >= 5}
    splits = [np.load(splits_dir / f"split_{i}_query_index_method.npy") for i in range(1, n_splits + 1)]

    rng = np.random.default_rng(42)
    size_cohorts, div_cohorts, needed = {}, {}, {si: set() for si in range(n_splits)}
    for si, qi in enumerate(splits):
        qct = all_ct[qi]
        elig = np.where(np.isin(qct, list(gt_idx_map)))[0]
        for N in POOL_SIZES:
            if len(elig) >= N:
                for rep in range(n_reps):
                    pool = rng.choice(elig, size=N, replace=False)
                    size_cohorts[(si, N, rep)] = pool
                    needed[si].update(pool[: min(N, 25)].tolist())
        abund = [ct for ct, cnt in pd.Series(qct[elig]).value_counts().items() if cnt >= 50]
        for tct in abund[:4] if len(abund) >= 4 else []:
            t_idx = np.where(qct == tct)[0]
            if len(t_idx) < 200:
                continue
            t50 = rng.choice(t_idx, size=50, replace=False)
            rem = np.setdiff1d(t_idx, t50)
            o0, o1, o2 = [np.where(qct == c)[0] for c in [c for c in abund if c != tct][:3]]
            if len(o0) >= 100 and len(o1) >= 66 and len(o2) >= 50:
                div_cohorts[(si, tct)] = (t50, {
                    1: np.concatenate([t50, rng.choice(rem, 150, replace=False)]),
                    2: np.concatenate([t50, rng.choice(rem, 50, replace=False), rng.choice(o0, 100, replace=False)]),
                    3: np.concatenate([t50, rng.choice(rem, 17, replace=False), rng.choice(o0, 67, replace=False), rng.choice(o1, 66, replace=False)]),
                    4: np.concatenate([t50, rng.choice(o0, 50, replace=False), rng.choice(o1, 50, replace=False), rng.choice(o2, 50, replace=False)]),
                })
                needed[si].update(t50[:25].tolist())

    sum_all = np.asarray(X_norm.sum(axis=0)).ravel().astype(np.float64)
    sq_all = np.asarray(X_sq.sum(axis=0)).ravel().astype(np.float64)
    n_tot = X_norm.shape[0]
    cache = {}
    for si, qi in enumerate(splits):
        rmask = np.ones(n_tot, dtype=bool); rmask[qi] = False
        ref_gidx = np.where(rmask)[0].astype(np.int32)
        Xq, Xq_sq = X_norm[qi], X_sq[qi]
        ranks, tie_corr = precompute_wilcoxon_ranks(X_norm[rmask]) if deg_method == "wilcoxon" else (None, None)
        rm = ((sum_all - np.asarray(Xq.sum(axis=0)).ravel()) / len(ref_gidx)).astype(np.float32)
        rv = np.maximum(((sq_all - np.asarray(Xq_sq.sum(axis=0)).ravel()) / len(ref_gidx)) - rm.astype(np.float64) ** 2, 0.0).astype(np.float32)
        cache[si] = (rmask, ref_gidx, ranks, tie_corr, rm, rv, Xq, Xq_sq, np.array(sorted(needed[si]), dtype=np.int32))

    size_rows, div_rows = [], []
    for raw_m, disp_m in MODELS_11:
        sz_acc = {(N, m): ([], [], []) for N in POOL_SIZES for m in ("Fixed Top50", "Query clustering")}
        dv_acc = {(C, m): ([], [], []) for C in CT_COUNTS for m in ("Fixed Top50", "Query clustering")}
        for si, qi in enumerate(splits):
            ep = find_embedding(emb_dir, raw_m, si + 1)
            if ep is None:
                continue
            emb = np.load(ep)
            rmask, ref_gidx, ranks, tie_corr, rm, rv, Xq, Xq_sq, nd = cache[si]
            q_emb, q_ct = emb[qi], all_ct[qi]
            _, I50 = faiss_cosine_search(emb[rmask], q_emb[nd], 50)
            if deg_method == "wilcoxon":
                ret_scores = batch_wilcoxon_variable_k([I50[j, :50] for j in range(len(nd))], ranks, tie_corr, gt_idx_map, [str(q_ct[i]) for i in nd])
            else:
                S = sp.csr_matrix((np.ones(len(nd) * 50, dtype=np.float32), (np.repeat(np.arange(len(nd)), 50), ref_gidx[I50.ravel()])), shape=(len(nd), n_tot))
                ret_scores = batch_welch_top100((S @ X_norm).toarray(), (S @ X_sq).toarray(), np.full(len(nd), 50.0, dtype=np.float32), rm, rv, len(ref_gidx), gt_idx_map, [str(q_ct[i]) for i in nd])
            ret_map = dict(zip(nd.tolist(), ret_scores))

            for N in POOL_SIZES:
                rf, pf, ff, rc, pc, fc = [], [], [], [], [], []
                for rep in range(n_reps):
                    pool = size_cohorts.get((si, N, rep))
                    if pool is None:
                        continue
                    ev = np.arange(min(N, 25))
                    for ei, cl in zip(ev, eval_leiden_pool(Xq[pool], Xq_sq[pool], q_emb[pool], q_ct[pool], ev, gt_idx_map)):
                        rt = ret_map[int(pool[ei])]
                        rf.append(rt[0]); pf.append(rt[1]); ff.append(rt[2])
                        rc.append(cl[0]); pc.append(cl[1]); fc.append(cl[2])
                if rf:
                    for k_i, arr in enumerate((rf, pf, ff)): sz_acc[(N, "Fixed Top50")][k_i].append(float(np.mean(arr)))
                    for k_i, arr in enumerate((rc, pc, fc)): sz_acc[(N, "Query clustering")][k_i].append(float(np.mean(arr)))

            for (csi, _), (t50, pools) in div_cohorts.items():
                if csi != si:
                    continue
                ev = np.arange(25)
                rts = [ret_map[int(t50[i])] for i in ev]
                for C in CT_COUNTS:
                    cl = eval_leiden_pool(Xq[pools[C]], Xq_sq[pools[C]], q_emb[pools[C]], q_ct[pools[C]], ev, gt_idx_map)
                    for k_i in range(3):
                        dv_acc[(C, "Fixed Top50")][k_i].append(float(np.mean([x[k_i] for x in rts])))
                        dv_acc[(C, "Query clustering")][k_i].append(float(np.mean([x[k_i] for x in cl])))

        for (N, mode), (rs, ps, fs) in sz_acc.items():
            if rs:
                size_rows.append({"dataset": ds_name, "method": disp_m, "query_size": N, "approach": mode, "recall": round(float(np.mean(rs)), 6), "precision": round(float(np.mean(ps)), 6), "f1": round(float(np.mean(fs)), 6)})
        for (C, mode), (rs, ps, fs) in dv_acc.items():
            if rs:
                div_rows.append({"dataset": ds_name, "method": disp_m, "n_celltypes": C, "approach": mode, "recall": round(float(np.mean(rs)), 6), "precision": round(float(np.mean(ps)), 6), "f1": round(float(np.mean(fs)), 6)})
    return size_rows, div_rows


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate Supplementary Figure S15 source CSVs.")
    p.add_argument("--pbmc-h5ad", type=Path, required=True)
    p.add_argument("--pbmc-splits-dir", type=Path, required=True)
    p.add_argument("--pbmc-emb-dir", type=Path, required=True)
    p.add_argument("--pbmc-marker-dir", type=Path, required=True)
    p.add_argument("--pancreas-h5ad", type=Path, required=True)
    p.add_argument("--pancreas-splits-dir", type=Path, required=True)
    p.add_argument("--pancreas-emb-dir", type=Path, required=True)
    p.add_argument("--cellmarker-xlsx", type=Path, required=True)
    p.add_argument("--deg-method", choices=["wilcoxon", "welch"], default="wilcoxon",
                   help="DEG engine (default: exact Scanpy Wilcoxon + BH-FDR < 0.05)")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    s1, d1 = run_dataset("PBMC", args.pbmc_h5ad, args.pbmc_splits_dir, args.pbmc_emb_dir, "CellType", "gene_name", 9, load_pbmc_markers(args.pbmc_marker_dir), deg_method=args.deg_method)
    s2, d2 = run_dataset("Pancreas", args.pancreas_h5ad, args.pancreas_splits_dir, args.pancreas_emb_dir, "celltype", None, 4, load_pancreas_markers(args.cellmarker_xlsx), deg_method=args.deg_method)
    pd.DataFrame(s1 + s2).to_csv(args.output_dir / "supp_s15_query_size.csv", index=False)
    pd.DataFrame(d1 + d2).to_csv(args.output_dir / "supp_s15_celltype_div.csv", index=False)
    print(f"Wrote S15 CSVs -> {args.output_dir}")


if __name__ == "__main__":
    main()
