#!/usr/bin/env python3
"""Upstream aggregator for Supplementary Figure S16 (Pancreas Adaptive Rare-Cell Markers).

Generates all three S16 source tables from raw ``pancreas.h5ad``, 11 model embeddings,
optional ``CellFishing.jl`` neighbor/similarity TSVs, ``local_window_adaptive.py`` (w=10),
and CellMarker 2.0 Human annotations:
  - ``supp_s16a_ref_composition.csv`` (Panel a: reference counts & [R]/[M]/[C] tags)
  - ``supp_s16bcd_examples.csv`` (Panels b-d: 3 SCimilarity rare-cell similarity curves)
  - ``supp_s16efg_rare_summary.csv`` (Panels e-g: 12-model Fixed Top-50 vs. Adaptive)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from _marker_utils import (
    MODELS_11, batch_welch_variable_k, batch_wilcoxon_variable_k,
    faiss_cosine_search, find_embedding, load_cellfishing_neighbors,
    load_pancreas_markers, precompute_wilcoxon_ranks, prep_norm_expr,
)
from local_window_adaptive import local_window_boundary


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate Supplementary Figure S16 source CSVs.")
    p.add_argument("--pancreas-h5ad", type=Path, required=True)
    p.add_argument("--pancreas-splits-dir", type=Path, required=True)
    p.add_argument("--pancreas-emb-dir", type=Path, required=True)
    p.add_argument("--cellmarker-xlsx", type=Path, required=True)
    p.add_argument("--cellfishing-dir", type=Path, default=None, help="Optional dir with pan_s{1..4}_{idx,sim}.tsv")
    p.add_argument("--deg-method", choices=["wilcoxon", "welch"], default="wilcoxon",
                   help="DEG engine (default: exact Scanpy Wilcoxon + BH-FDR < 0.05)")
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(args.pancreas_h5ad)
    all_ct = adata.obs["celltype"].astype(str).to_numpy()
    all_tech = adata.obs["tech"].astype(str).to_numpy()
    all_bc = adata.obs_names.astype(str).to_numpy()
    X_norm, gnames = prep_norm_expr(adata)
    X_sq = X_norm.copy(); X_sq.data **= 2
    g_to_i = {g: i for i, g in enumerate(gnames)}
    gt_idx_map = {ct: np.array([g_to_i[g] for g in gs if g in g_to_i], dtype=np.int32) for ct, gs in load_pancreas_markers(args.cellmarker_xlsx).items()}
    gt_idx_map = {ct: idx for ct, idx in gt_idx_map.items() if len(idx) >= 5}

    splits = [np.load(args.pancreas_splits_dir / f"split_{i}_query_index_method.npy") for i in range(1, 5)]
    all_types = sorted(np.unique(all_ct))
    comp_rows, split_meta, type_cats = [], [], {c: set() for c in all_types}

    for si, qi in enumerate(splits):
        tech = str(np.unique(all_tech[qi])[0])
        rmask = np.ones(len(all_ct), dtype=bool); rmask[qi] = False
        ref_ct, n_ref = all_ct[rmask], int(rmask.sum())
        vc = pd.Series(ref_ct).value_counts()
        rare_types = set()
        for c in all_types:
            cnt = int(vc.get(c, 0))
            frac = cnt / float(n_ref)
            cat = "R" if frac < 0.01 else ("M" if frac < 0.05 else "C")
            type_cats[c].add(cat)
            if cat == "R":
                rare_types.add(c)
            comp_rows.append({"celltype": c, "excluded_platform": tech, "split": si + 1, "ref_count": cnt, "ref_total": n_ref, "ref_pct": round(100.0 * frac, 4), "category": cat})
        Xr, Xr_sq = X_norm[rmask], X_sq[rmask]
        ranks, tie_corr = precompute_wilcoxon_ranks(Xr) if args.deg_method == "wilcoxon" else (None, None)
        rm = np.asarray(Xr.mean(axis=0)).ravel().astype(np.float32)
        rv = np.maximum(np.asarray(Xr_sq.mean(axis=0)).ravel().astype(np.float32) - rm * rm, 0.0)
        rare_local = np.array([li for li, g in enumerate(qi) if (all_ct[g] in rare_types and all_ct[g] in gt_idx_map)], dtype=np.int32)
        split_meta.append((si, tech, qi, rmask, ref_ct, n_ref, Xr, Xr_sq, ranks, tie_corr, rm, rv, rare_local))

    ord_c = {"R": 0, "M": 1, "C": 2}
    for r in comp_rows:
        r["label_tag"] = "[" + "/".join(sorted(type_cats[r["celltype"]], key=ord_c.get)) + "]"
    pd.DataFrame(comp_rows).to_csv(args.output_dir / "supp_s16a_ref_composition.csv", index=False)

    total_rare = sum(len(x[12]) for x in split_meta)
    models = list(MODELS_11) + ([("cellfishing", "CellFishing.jl")] if args.cellfishing_dir else [])
    rare_rows, ex_rows = [], []

    for raw_m, disp_m in models:
        plat_sc = {"Fixed Top50": [], "Adaptive": []}
        for si, tech, qi, rmask, ref_ct, n_ref, Xr, Xr_sq, ranks, tie_corr, rm, rv, rq in split_meta:
            if len(rq) == 0:
                continue
            q_cts = [str(all_ct[qi[li]]) for li in rq]
            if raw_m == "cellfishing" and args.cellfishing_dir:
                I50_full = load_cellfishing_neighbors(
                    args.cellfishing_dir / f"pan_s{si + 1}_idx.tsv",
                    ref_barcodes=all_bc[rmask], k=50, query_barcodes=all_bc[qi],
                )
                D50_full = pd.read_csv(args.cellfishing_dir / f"pan_s{si + 1}_sim.tsv", sep="\t").iloc[:, 1:51].to_numpy(dtype=np.float64)
                I50 = I50_full[rq] if len(I50_full) == len(qi) else I50_full[: len(rq)]
                D50 = D50_full[rq] if len(D50_full) == len(qi) else D50_full[: len(rq)]
            else:
                ep = find_embedding(args.pancreas_emb_dir, raw_m, si + 1)
                if ep is None:
                    continue
                emb = np.load(ep)
                D50, I50 = faiss_cosine_search(emb[rmask], emb[qi[rq]], 50)

            adp_info, adp_nbrs = [], []
            for j in range(len(rq)):
                res = local_window_boundary(D50[j, :50], width=10)
                res["keep"] = int(50 - res["n_below_threshold"]) if res["status"] == "found" else 50
                adp_info.append(res)
                adp_nbrs.append(I50[j, : res["keep"]])

            if args.deg_method == "wilcoxon":
                sc_fix = batch_wilcoxon_variable_k([I50[j, :50] for j in range(len(rq))], ranks, tie_corr, gt_idx_map, q_cts)
                sc_adp = batch_wilcoxon_variable_k(adp_nbrs, ranks, tie_corr, gt_idx_map, q_cts)
            else:
                sc_fix = batch_welch_variable_k([I50[j, :50] for j in range(len(rq))], Xr, Xr_sq, rm, rv, n_ref, gt_idx_map, q_cts)
                sc_adp = batch_welch_variable_k(adp_nbrs, Xr, Xr_sq, rm, rv, n_ref, gt_idx_map, q_cts)
            plat_sc["Fixed Top50"].append(tuple(float(np.mean([x[k] for x in sc_fix])) for k in range(3)))
            plat_sc["Adaptive"].append(tuple(float(np.mean([x[k] for x in sc_adp])) for k in range(3)))

            if raw_m == "scimilarity" and si in {1, 2, 3}:
                pid, wct, mode = {1: ("b", "mast", "gain"), 3: ("c", "macrophage", "gain"), 2: ("d", "mast", "zero")}[si]
                cands = [(j, int(np.sum(ref_ct[I50[j, :50]] == wct)), adp_info[j]["keep"], int(np.sum(ref_ct[I50[j, : adp_info[j]["keep"]]] == wct)), sc_fix[j][0], sc_adp[j][0]) for j in range(len(rq)) if q_cts[j] == wct]
                if cands:
                    bj, s50, kp, sad, r50, rad = max(cands, key=lambda x: (x[5] - x[4], x[3] / max(x[2], 1))) if mode == "gain" else min(cands, key=lambda x: (x[1], x[5]))
                    info, rcnt = adp_info[bj], int(np.sum(ref_ct == wct))
                    for rk in range(50):
                        ex_rows.append({
                            "panel": pid, "platform": tech, "celltype": wct, "query_idx": int(qi[rq[bj]]), "ref_count": rcnt, "ref_total": n_ref,
                            "rank": rk + 1, "similarity": round(float(D50[bj, rk]), 6), "same_type": int(ref_ct[I50[bj, rk]] == wct),
                            "retained_adaptive": int(rk + 1 <= kp), "adaptive_keep": kp, "knee_rank": int(info["knee_rank"]) if np.isfinite(info["knee_rank"]) else 50,
                            "left_mean": round(float(info.get("left_mean", np.nan)), 6), "right_mean": round(float(info.get("right_mean", np.nan)), 6),
                            "fixed_same": s50, "adaptive_same": sad, "fixed_recall": round(float(r50), 6), "adaptive_recall": round(float(rad), 6),
                        })

        for mode, vals in plat_sc.items():
            if vals:
                rare_rows.append({"method": disp_m, "mode": mode, "recall": round(float(np.mean([x[0] for x in vals])), 6), "precision": round(float(np.mean([x[1] for x in vals])), 6), "f1": round(float(np.mean([x[2] for x in vals])), 6), "n_rare_queries": total_rare})

    pd.DataFrame(ex_rows).to_csv(args.output_dir / "supp_s16bcd_examples.csv", index=False)
    pd.DataFrame(rare_rows).to_csv(args.output_dir / "supp_s16efg_rare_summary.csv", index=False)
    print(f"Wrote S16 CSVs -> {args.output_dir}")


if __name__ == "__main__":
    main()
