#!/usr/bin/env python
"""
Build the Large-Scale Multi-Organ Zero-Leakage Human Atlas Benchmark (Option A):
  - Reference: Tabula Sapiens All Cells (500,000 stratified cells preserving ALL 180 fine-grained
    Cell Ontology classes across 28 organs / 75 tissues and multiple donors/assays; Science 2022 / v2)
  - Query (100% Zero Pretraining Leakage — ALL peer-reviewed 2026 publications!):
      1. Lung (Jul 2026, J Heart Lung Transplant)
      2. Ileum / Small Intestine (Sep 2026, eLife)
      3. Adipose Tissue (Aug 2026, Nature Communications)
      4. Normal Adult Kidney Cortex (Jul 2026, JCI Insight)
      5. Human Liver (Apr 2026, Nature Communications)
      6. Blood / PBMC 10x Multiome (Feb 2026, JCI Insight — already local!)
  All matched STRICTLY via official CZ CELLxGENE cell_type_ontology_term_id (CL:...) — ZERO manual relabeling!
"""
import os, json, subprocess, time, h5py
import numpy as np
import pandas as pd
import anndata as ad
import scipy.sparse as sp

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
END2END_ROOT = os.environ.get("SCRET_END2END_DIR", os.path.join(RESULTS_ROOT, "end2end"))
BASE = os.environ.get("SCRET_LARGE_ATLAS_DIR", os.path.join(END2END_ROOT, "large_atlas"))
RAW = os.path.join(BASE, "raw")
os.makedirs(RAW, exist_ok=True)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_manifest_cand = os.path.join(SCRIPT_DIR, "cz_manifest.json")
if not os.path.exists(_manifest_cand):
    _manifest_cand = os.path.join(BASE, "cz_manifest.json")
manifest = json.load(open(_manifest_cand))


def download_file(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 10_000_000:
        print(f"  [skip] {os.path.basename(dest)} ({os.path.getsize(dest)/1e9:.2f} GB)", flush=True)
        return
    t0 = time.perf_counter()
    print(f"  [dl] {os.path.basename(dest)} ...", flush=True)
    subprocess.run(["curl", "-L", "--fail", "--retry", "3", "-sS", "-o", dest, url], check=True)
    print(f"  [ok] {os.path.basename(dest)}: {os.path.getsize(dest)/1e9:.2f} GB in {time.perf_counter()-t0:.1f}s", flush=True)


def extract_raw_counts(a):
    """Ensure .X holds raw unnormalized counts (CZ CELLxGENE stores raw in .raw.X when .X is normalized)."""
    x = a.X[:min(50, a.n_obs)]
    if sp.issparse(x):
        x = x.toarray()
    if not np.allclose(x, np.round(x)) and a.raw is not None:
        raw_x = a.raw.X
        raw_var = a.raw.var.copy()
        if raw_x.shape[1] == a.n_vars and (a.raw.var_names == a.var_names).all():
            return sp.csr_matrix(raw_x, dtype=np.float32), a.var.copy()
        return sp.csr_matrix(raw_x, dtype=np.float32), raw_var
    return sp.csr_matrix(a.X, dtype=np.float32), a.var.copy()


def read_selected_raw_csr_fast(h5_path, sel_idx, n_obs, n_vars, chunk_size=50_000):
    """Fast contiguous HDF5 CSR chunk reader for huge backed AnnData (uses raw/X if present)."""
    sel_mask = np.zeros(n_obs, dtype=bool)
    sel_mask[sel_idx] = True
    with h5py.File(h5_path, "r") as f:
        grp = f["raw/X"] if ("raw" in f and "X" in f["raw"]) else f["X"]
        enc = grp.attrs.get("encoding-type", "")
        if isinstance(enc, bytes):
            enc = enc.decode()
        shape = tuple(grp.attrs["shape"]) if "shape" in grp.attrs else (n_obs, n_vars)
        if "csr" in str(enc):
            indptr_all = grp["indptr"][:]
            data_ds = grp["data"]
            idx_ds = grp["indices"]
            chunks = []
            for s in range(0, n_obs, chunk_size):
                e = min(n_obs, s + chunk_size)
                local_sel = np.where(sel_mask[s:e])[0]
                if len(local_sel) == 0:
                    continue
                p0, p1 = int(indptr_all[s]), int(indptr_all[e])
                sub_indptr = indptr_all[s:e + 1] - p0
                sub_data = data_ds[p0:p1].astype(np.float32, copy=False)
                sub_idx = idx_ds[p0:p1]
                mat = sp.csr_matrix((sub_data, sub_idx, sub_indptr), shape=(e - s, shape[1]))
                chunks.append(mat[local_sel])
            return sp.vstack(chunks, format="csr")
    # Fallback for non-CSR: load full in memory (server has 251 GB RAM)
    a_full = ad.read_h5ad(h5_path)
    sub = a_full[sel_idx]
    X_sub, _ = extract_raw_counts(sub)
    return X_sub


def main():
    print("=== Step 1: Downloading 5 unseen 2026 organ datasets + Tabula Sapiens All Cells ===", flush=True)
    for k in ["Liver26", "Ileum26", "Kidney26", "Adip26", "Lung26", "TS_All"]:
        download_file(manifest[k]["url"], f"{RAW}/{k}.h5ad")

    print("\n=== Step 2: Building Stratified 500,000-cell Tabula Sapiens Reference (preserving ALL 180 CL classes) ===", flush=True)
    ts_b = ad.read_h5ad(f"{RAW}/TS_All.h5ad", backed="r")
    obs_ts = ts_b.obs[["cell_type_ontology_term_id", "cell_type", "tissue_in_publication", "donor_id", "assay", "method"]].copy() \
        if "tissue_in_publication" in ts_b.obs.columns else ts_b.obs[["cell_type_ontology_term_id", "cell_type", "tissue", "donor_id", "assay"]].copy()
    ts_ct_ids = obs_ts["cell_type_ontology_term_id"].astype(str)
    print(f"  TS_All loaded backed: {ts_b.n_obs:,} cells x {ts_b.n_vars:,} genes, {ts_ct_ids.nunique()} unique CL classes", flush=True)

    # Stratified sample of 500,000 cells: keep ALL cells of rare classes (<500 cells), proportional for abundant classes
    rng = np.random.default_rng(42)
    target_n = 500_000
    vc = ts_ct_ids.value_counts()
    rare_mask = ts_ct_ids.isin(vc[vc <= 500].index)
    rare_idx = np.where(rare_mask.to_numpy())[0]
    abund_idx = np.where(~rare_mask.to_numpy())[0]
    rem = target_n - len(rare_idx)
    # Proportional stratified draw on abundant classes
    abund_cts = ts_ct_ids.iloc[abund_idx]
    chosen_abund = []
    frac = rem / len(abund_idx)
    for ct, grp in abund_cts.groupby(abund_cts):
        pos = abund_idx[abund_cts.index.get_indexer(grp.index)]
        k_draw = max(500, int(round(len(pos) * frac)))
        k_draw = min(k_draw, len(pos))
        chosen_abund.append(rng.choice(pos, size=k_draw, replace=False))
    sel_idx = np.sort(np.concatenate([rare_idx] + chosen_abund))
    if len(sel_idx) > target_n:
        # trim excess randomly from largest classes only
        extra = len(sel_idx) - target_n
        drop_pool = np.setdiff1d(sel_idx, rare_idx)
        drop = rng.choice(drop_pool, size=extra, replace=False)
        sel_idx = np.setdiff1d(sel_idx, drop)
    print(f"  Selected {len(sel_idx):,} reference cells covering {ts_ct_ids.iloc[sel_idx].nunique()} CL classes", flush=True)

    # Materialize selected rows via ultra-fast sequential HDF5 CSR chunks (raw counts!)
    t_rd = time.perf_counter()
    obs_sel = ts_b.obs.iloc[sel_idx].copy()
    var_ref = ts_b.raw.var.copy() if (ts_b.raw is not None and ts_b.raw.n_vars == ts_b.n_vars) else ts_b.var.copy()
    # Preserve feature_name from ts_b.var if raw.var lacks it
    if "feature_name" not in var_ref.columns and "feature_name" in ts_b.var.columns and len(var_ref) == len(ts_b.var):
        var_ref["feature_name"] = ts_b.var["feature_name"].values
    n_obs_ts, n_vars_ts = ts_b.n_obs, ts_b.n_vars
    ts_b.file.close()
    X_ref = read_selected_raw_csr_fast(f"{RAW}/TS_All.h5ad", sel_idx, n_obs_ts, n_vars_ts)
    print(f"  Materialized TS 500k raw CSR {X_ref.shape} (nnz={X_ref.nnz:,}) in {time.perf_counter()-t_rd:.1f}s", flush=True)
    # Build clean reference AnnData
    ref_obs = pd.DataFrame({
        "cell_type_ontology_term_id": obs_sel["cell_type_ontology_term_id"].astype(str).values,
        "cell_type": obs_sel["cell_type"].astype(str).values,
        "organ": obs_sel["tissue"].astype(str).values,
        "donor_id": obs_sel["donor_id"].astype(str).values,
        "assay": obs_sel["assay"].astype(str).values,
        "batch": (obs_sel["donor_id"].astype(str) + "_" + obs_sel["assay"].astype(str)).values,
    }, index=obs_sel.index.astype(str))
    feat_col = "feature_name" if "feature_name" in var_ref.columns else None
    ref_var = pd.DataFrame({
        "ensembl_id": var_ref.index.astype(str).values,
        "feature_name": var_ref[feat_col].astype(str).values if feat_col else var_ref.index.astype(str).values,
    }, index=var_ref.index.astype(str))
    ref_ad = ad.AnnData(X=X_ref, obs=ref_obs, var=ref_var)
    ref_cl_set = set(ref_obs["cell_type_ontology_term_id"].unique())
    del obs_sel, X_ref

    print("\n=== Step 3: Building Unseen 2026 Multi-Organ Query Cohort (6 independent 2026 studies, exact CL match) ===", flush=True)
    qry_sources = [
        ("Lung_2026",   f"{RAW}/Lung26.h5ad",   "Lung"),
        ("Ileum_2026",  f"{RAW}/Ileum26.h5ad",  "Small Intestine"),
        ("Adipose_2026",f"{RAW}/Adip26.h5ad",   "Adipose"),
        ("Kidney_2026", f"{RAW}/Kidney26.h5ad", "Kidney"),
        ("Liver_2026",  f"{RAW}/Liver26.h5ad",  "Liver"),
        ("Blood_2026",  os.path.join(END2END_ROOT, "pbmc2026", "qry_pbmc_2026_v1.h5ad"), "Blood (Multiome)"),
    ]
    qry_parts = []
    meta_rows = []
    for study_name, path, organ_lbl in qry_sources:
        a = ad.read_h5ad(path)
        if study_name == "Blood_2026" and "timepoint" in a.obs.columns:
            a = a[a.obs["timepoint"].astype(str).str.contains("V1", na=False)].copy()
        cl_col = a.obs["cell_type_ontology_term_id"].astype(str)
        keep_m = cl_col.isin(ref_cl_set)
        # Keep only CL classes with >= 10 cells in this study for clean evaluation
        vc_q = cl_col[keep_m].value_counts()
        valid_cls = set(vc_q[vc_q >= 10].index)
        a = a[cl_col.isin(valid_cls)].copy()
        # Stratified subsample to 10,000 cells per organ (preserving all rare classes)
        if a.n_obs > 10_000:
            ct_s = a.obs["cell_type_ontology_term_id"].astype(str)
            vc_s = ct_s.value_counts()
            r_idx = np.where(ct_s.isin(vc_s[vc_s <= 100].index).to_numpy())[0]
            ab_idx = np.where(~ct_s.isin(vc_s[vc_s <= 100].index).to_numpy())[0]
            rem_q = 10_000 - len(r_idx)
            ab_s = ct_s.iloc[ab_idx]
            frac_q = rem_q / len(ab_idx)
            picks = []
            for _, g in ab_s.groupby(ab_s):
                pos = ab_idx[ab_s.index.get_indexer(g.index)]
                kd = min(len(pos), max(50, int(round(len(pos) * frac_q))))
                picks.append(rng.choice(pos, size=kd, replace=False))
            sel_q = np.sort(np.concatenate([r_idx] + picks))
            if len(sel_q) > 10_000:
                extra_q = len(sel_q) - 10_000
                dp = np.setdiff1d(sel_q, r_idx)
                sel_q = np.setdiff1d(sel_q, rng.choice(dp, size=extra_q, replace=False))
            a = a[sel_q].copy()

        Xq, vq = extract_raw_counts(a)
        fc = "feature_name" if "feature_name" in vq.columns else None
        q_obs = pd.DataFrame({
            "cell_type_ontology_term_id": a.obs["cell_type_ontology_term_id"].astype(str).values,
            "cell_type": a.obs["cell_type"].astype(str).values,
            "study": study_name,
            "organ": organ_lbl,
            "assay": a.obs["assay"].astype(str).values if "assay" in a.obs.columns else "10x",
        }, index=[f"{study_name}__{x}" for x in a.obs_names.astype(str)])
        q_var = pd.DataFrame({
            "ensembl_id": vq.index.astype(str).values,
            "feature_name": vq[fc].astype(str).values if fc else vq.index.astype(str).values,
        }, index=vq.index.astype(str))
        qa = ad.AnnData(X=Xq, obs=q_obs, var=q_var)
        qry_parts.append(qa)
        n_cl = q_obs["cell_type_ontology_term_id"].nunique()
        meta_rows.append({"study": study_name, "organ": organ_lbl, "n_cells": int(qa.n_obs), "n_cl_types": int(n_cl)})
        print(f"  {study_name:14s} ({organ_lbl:16s}): {qa.n_obs:6,d} cells, {n_cl:2d} exact shared CL classes", flush=True)

    # Intersect Ensembl genes across ref and all 6 query organs
    common_genes = ref_ad.var_names
    for qa in qry_parts:
        common_genes = common_genes.intersection(qa.var_names)
    print(f"\n  Common Ensembl genes across TS 500k + all 6 unseen 2026 cohorts: {len(common_genes):,}", flush=True)

    ref_ad = ref_ad[:, common_genes].copy()
    qry_ad = ad.concat([qa[:, common_genes] for qa in qry_parts], join="inner")
    qry_ad.var = ref_ad.var.copy()

    # Map canonical CL label names from reference
    cl2name = ref_ad.obs.groupby("cell_type_ontology_term_id")["cell_type"].agg(lambda s: s.value_counts().index[0]).to_dict()
    ref_ad.obs["harmonized_ct"] = ref_ad.obs["cell_type_ontology_term_id"].map(cl2name)
    qry_ad.obs["harmonized_ct"] = qry_ad.obs["cell_type_ontology_term_id"].map(cl2name)

    ref_path = f"{BASE}/ref_ts500k.h5ad"
    qry_path = f"{BASE}/qry_6organ_2026.h5ad"
    ref_ad.write_h5ad(ref_path)
    qry_ad.write_h5ad(qry_path)
    summary = {
        "ref_cells": int(ref_ad.n_obs), "ref_genes": int(ref_ad.n_vars),
        "ref_cl_classes": int(ref_ad.obs["cell_type_ontology_term_id"].nunique()),
        "ref_tissues": int(ref_ad.obs["organ"].nunique()),
        "ref_batches": int(ref_ad.obs["batch"].nunique()),
        "qry_cells": int(qry_ad.n_obs),
        "qry_cl_classes": int(qry_ad.obs["cell_type_ontology_term_id"].nunique()),
        "qry_studies": meta_rows,
    }
    json.dump(summary, open(f"{BASE}/atlas_summary.json", "w"), indent=2)
    print("\n=== SAVED LARGE MULTI-ORGAN ATLAS BENCHMARK ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
