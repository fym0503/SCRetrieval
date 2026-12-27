#!/usr/bin/env python3
"""Upstream aggregator for Supplementary Figure S17 (Common Pancreas Fixed-K vs Adaptive-1000).

Evaluates the 6 common Pancreas cell types (alpha, beta, ductal, acinar, delta, gamma;
exact 747 sampled common queries via ``sample(n=200, random_state=42)`` per split) across
11 embedding models, writing:
  - ``supp_s17af_common_curves.csv`` (Panels a-f: Fixed K vs. Adaptive-1000 recall curves)
  - ``supp_s17gl_scatter.csv`` & ``supp_s17gl_spearman.csv`` (Panels g-l: Top-K AvgAcc vs. Recall)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from _marker_utils import (
    MODELS_11, batch_welch_variable_k, batch_wilcoxon_variable_k,
    faiss_cosine_search, find_embedding, load_pancreas_markers,
    precompute_wilcoxon_ranks, prep_norm_expr,
)
from local_window_adaptive import local_window_boundary

COMMON_TYPES = ["alpha", "beta", "ductal", "acinar", "delta", "gamma"]
K_GRID = [50, 100, 200, 500, 1000]


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate Supplementary Figure S17 source CSVs.")
    p.add_argument("--pancreas-h5ad", type=Path, required=True)
    p.add_argument("--pancreas-splits-dir", type=Path, required=True)
    p.add_argument("--pancreas-emb-dir", type=Path, required=True)
    p.add_argument("--cellmarker-xlsx", type=Path, required=True)
    p.add_argument("--deg-method", choices=["wilcoxon", "welch"], default="wilcoxon",
                   help="DEG engine (default: exact Scanpy Wilcoxon + BH-FDR < 0.05)")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(args.pancreas_h5ad)
    all_ct = adata.obs["celltype"].astype(str).to_numpy()
    X_norm, gnames = prep_norm_expr(adata)
    X_sq = X_norm.copy(); X_sq.data **= 2
    g_to_i = {g: i for i, g in enumerate(gnames)}
    gt_idx_map = {ct: np.array([g_to_i[g] for g in gs if g in g_to_i], dtype=np.int32) for ct, gs in load_pancreas_markers(args.cellmarker_xlsx).items()}
    gt_idx_map = {ct: idx for ct, idx in gt_idx_map.items() if len(idx) >= 5}

    splits = [np.load(args.pancreas_splits_dir / f"split_{i}_query_index_method.npy") for i in range(1, 5)]
    split_meta = []
    for si, qi in enumerate(splits):
        rmask = np.ones(len(all_ct), dtype=bool); rmask[qi] = False
        ref_ct, n_ref = all_ct[rmask], int(rmask.sum())
        vc = pd.Series(ref_ct).value_counts()
        comm_types = {c for c, cnt in vc.items() if cnt / float(n_ref) >= 0.05 and c in COMMON_TYPES}
        sub200 = pd.Series(np.arange(len(qi))).sample(n=200, random_state=42).to_numpy()
        cq = np.array([int(li) for li in sub200 if all_ct[qi[li]] in comm_types], dtype=np.int32)
        Xr, Xr_sq = X_norm[rmask], X_sq[rmask]
        ranks, tie_corr = precompute_wilcoxon_ranks(Xr) if args.deg_method == "wilcoxon" else (None, None)
        rm = np.asarray(Xr.mean(axis=0)).ravel().astype(np.float32)
        rv = np.maximum(np.asarray(Xr_sq.mean(axis=0)).ravel().astype(np.float32) - rm * rm, 0.0)
        split_meta.append((si, qi, rmask, ref_ct, n_ref, Xr, Xr_sq, ranks, tie_corr, rm, rv, cq))

    curve_rows = []
    scatter_all: dict[int, tuple[list[str], list[float], list[float]]] = {K: ([], [], []) for K in K_GRID + [2000]}

    for raw_m, disp_m in MODELS_11:
        ct_fix = {(ct, K): [] for ct in COMMON_TYPES for K in (K_GRID + [2000] if ct == "alpha" else K_GRID)}
        ct_adp = {ct: [] for ct in COMMON_TYPES}
        for si, qi, rmask, ref_ct, n_ref, Xr, Xr_sq, ranks, tie_corr, rm, rv, cq in split_meta:
            ep = find_embedding(args.pancreas_emb_dir, raw_m, si + 1)
            if ep is None:
                continue
            emb = np.load(ep)
            max_k = min(2000, n_ref)
            D, I = faiss_cosine_search(emb[rmask], emb[qi[cq]], max_k)
            q_cts = [str(all_ct[qi[li]]) for li in cq]

            def _score_k(nbrs, cts_sub):
                if args.deg_method == "wilcoxon":
                    return batch_wilcoxon_variable_k(nbrs, ranks, tie_corr, gt_idx_map, cts_sub)
                return batch_welch_variable_k(nbrs, Xr, Xr_sq, rm, rv, n_ref, gt_idx_map, cts_sub)

            adp_nbrs = [I[j, : (int(1000 - res["n_below_threshold"]) if res["status"] == "found" else 1000)] for j in range(len(q_cts)) for res in [local_window_boundary(D[j, :1000], width=10)]]
            sc_adp = _score_k(adp_nbrs, q_cts)
            for ct in COMMON_TYPES:
                vs = [sc_adp[j][0] for j in range(len(q_cts)) if q_cts[j] == ct]
                if vs: ct_adp[ct].append(float(np.mean(vs)))

            for K in K_GRID:
                sc_k = _score_k([I[j, :K] for j in range(len(q_cts))], q_cts)
                for j in range(len(q_cts)):
                    scatter_all[K][0].append(disp_m)
                    scatter_all[K][1].append(float(np.mean(ref_ct[I[j, :K]] == q_cts[j])))
                    scatter_all[K][2].append(float(sc_k[j][0]))
                for ct in COMMON_TYPES:
                    vs = [sc_k[j][0] for j in range(len(q_cts)) if q_cts[j] == ct]
                    if vs: ct_fix[(ct, K)].append(float(np.mean(vs)))

            aj = [j for j in range(len(q_cts)) if q_cts[j] == "alpha"]
            if aj and max_k >= 2000:
                sc_2k = _score_k([I[j, :2000] for j in aj], ["alpha"] * len(aj))
                ct_fix[("alpha", 2000)].append(float(np.mean([x[0] for x in sc_2k])))
                for ia, j in enumerate(aj):
                    scatter_all[2000][0].append(disp_m)
                    scatter_all[2000][1].append(float(np.mean(ref_ct[I[j, :2000]] == "alpha")))
                    scatter_all[2000][2].append(float(sc_2k[ia][0]))

        for ct in COMMON_TYPES:
            for K in (K_GRID + [2000] if ct == "alpha" else K_GRID):
                if ct_fix[(ct, K)]:
                    curve_rows.append({"celltype": ct, "method": disp_m, "mode": "Fixed", "K": K, "recall": round(float(np.mean(ct_fix[(ct, K)])), 6)})
            if ct_adp[ct]:
                curve_rows.append({"celltype": ct, "method": disp_m, "mode": "Adaptive-1000", "K": 1000, "recall": round(float(np.mean(ct_adp[ct])), 6)})

    pd.DataFrame(curve_rows).to_csv(args.output_dir / "supp_s17af_common_curves.csv", index=False)
    rho_rows, scat_rows, rng = [], [], np.random.default_rng(42)
    for K, (ms, accs, recs) in scatter_all.items():
        if not accs:
            continue
        rho_rows.append({"K": K, "n_points": len(accs), "spearman_rho": round(float(spearmanr(accs, recs).statistic), 4)})
        for p_i in np.sort(rng.choice(len(accs), size=min(2500, len(accs)), replace=False)):
            scat_rows.append({"K": K, "method": ms[p_i], "top_k_acc": round(float(accs[p_i]), 4), "recall": round(float(recs[p_i]), 4)})
    pd.DataFrame(rho_rows).to_csv(args.output_dir / "supp_s17gl_spearman.csv", index=False)
    pd.DataFrame(scat_rows).to_csv(args.output_dir / "supp_s17gl_scatter.csv", index=False)
    print(f"Wrote S17 CSVs -> {args.output_dir}")


if __name__ == "__main__":
    main()
