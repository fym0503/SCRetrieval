#!/usr/bin/env python
"""
Authoritative multi-region public AD spatial validation (Reviewer #3 Comment 2):
  1. GSE220442 Human MTG Visium (Chen et al., Nat Neurosci 2023): ALL 6 slices (3 AD vs 3 Control, 25,293 spots)
  2. GSE233208 Human PFC Visium (Miyoshi & Swarup, Nat Genet 2024): ALL 39 slices (Control / earlyAD / AD / AD_DS, 115,451 spots) + Braak Tangle & Amyloid Plaque Stage
  3. GSE233208 Mouse 5xFAD Cross-Species Visium (Miyoshi & Swarup, Nat Genet 2024): ALL 80 slices (4mo/6mo/8mo/12mo WT vs 5xFAD, 212,249 spots)

All queried against the 1,035,180-cell Focused AD Atlas using official SCimilarity (annotation_model_v1).
Computes:
  - sim_healthy_top50 (exact R1 st_scatter_map.py metric against Disease==NO cells)
  - sim_all_top50 (exact R1 st_heatmap.py metric against all 1M cells)
  - frac_AD_top50 (fraction of Top-50 retrieved Focused AD Atlas neighbors from AD donors)
  - Compartment-stratified (within-layer) AD vs Control tests (spot-level + slice-level + OLS adjusted for Layer & log1p(UMI) & log1p(nGenes))
  - Orthogonal validation vs Braak Tangle Stage, Amyloid Plaque Stage, and published PIG / DAM / Reactive-Astrocyte pathology modules!
"""
import os, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, spearmanr
import faiss
from scimilarity import CellEmbedding, align_dataset
from scimilarity.utils import lognorm_counts

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
MODELS_ROOT = os.environ.get("SCRET_MODELS_DIR", os.path.join(REPO_ROOT, "models"))
AD_DATA_DIR = os.environ.get("SCRET_AD_DATA_DIR", os.path.join(DATA_ROOT, "ad_validation"))

MODEL_DIR = os.environ.get("SCIMILARITY_MODEL_DIR", os.path.join(MODELS_ROOT, "scimilarity", "annotation_model_v1"))
REF_EMB_PATH = os.environ.get("SCRET_AD_REF_EMB", os.path.join(AD_DATA_DIR, "scimilarity_ref_embeds.npy"))
REF_OBS_PATH = os.environ.get("SCRET_AD_REF_OBS", os.path.join(AD_DATA_DIR, "combined_reference_obs.csv.gz"))
OUT_DIR = os.environ.get("SCRET_AD_BASE_RES_DIR", os.path.join(RESULTS_ROOT, "ad_validation", "results"))
os.makedirs(OUT_DIR, exist_ok=True)

# Published AD pathology signatures (Chen et al. Cell 2020 PIG; Keren-Shaul et al. Cell 2017 DAM; Habib et al. Nat Neurosci 2020 DAA)
PATHOLOGY_MODULES = {
    "PIG_plaque": ["APOE", "C1QA", "C1QB", "C1QC", "CTSD", "CTSS", "TYROBP", "TREM2", "CD74", "HLA-DRA", "HLA-DRB1", "B2M", "FTL", "FTH1", "GPNMB", "SPP1", "GFAP", "VIM", "CLU", "CST3", "PSAP", "GRN", "SERPINA3", "ITGB2", "LAPTM5"],
    "DAM_microglia": ["TREM2", "TYROBP", "APOE", "SPP1", "GPNMB", "ITGAX", "CLEC7A", "CST7", "LPL", "CD9", "CD63", "CTSB", "CTSD", "CTSL", "FTH1", "B2M", "C1QA", "C1QB", "C1QC", "AIF1"],
    "Reactive_Astro": ["GFAP", "VIM", "CLU", "SERPINA3", "CD44", "OSMR", "CHI3L1", "C3", "S100B", "AQP4", "APOE", "CRYAB", "HSPB1", "MT1E", "MT2A"],
    "Myelin_WM": ["MBP", "PLP1", "MOBP", "MOG", "MAG", "CNP", "CLDN11", "ERMN", "OPALIN", "TF", "MAL"],
    "Synaptic_Excit": ["SNAP25", "SYT1", "SYN1", "SLC17A7", "CAMK2A", "NRGN", "GRIN1", "GRIN2B", "DLG4", "SYNGR1", "VSNL1", "ENC1", "PCP4", "RORB", "CUX2"],
}

def compute_module_scores(adata, uppercase_var=False):
    a = adata.copy()
    if uppercase_var:
        a.var_names = a.var_names.astype(str).str.upper()
        a.var_names_make_unique()
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    var_set = set(a.var_names)
    scores = {}
    for name, genes in PATHOLOGY_MODULES.items():
        present = [g for g in genes if g in var_set]
        if len(present) >= 3:
            X = a[:, present].X
            if sp.issparse(X): X = X.toarray()
            scores[f"mod_{name}"] = np.asarray(X, dtype=np.float32).mean(axis=1)
        else:
            scores[f"mod_{name}"] = np.full(a.n_obs, np.nan, dtype=np.float32)
    return pd.DataFrame(scores, index=adata.obs_names)

def embed_scimilarity(adata, ce, uppercase_genes=False, batch_size=20000):
    n = adata.n_obs
    embs = np.empty((n, 128), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        sub = adata[start:end].copy()
        if uppercase_genes:
            sub.var_names = sub.var_names.astype(str).str.upper()
            sub.var_names_make_unique()
        sub = align_dataset(sub, ce.gene_order)
        sub.layers["counts"] = sub.X
        sub = lognorm_counts(sub)
        embs[start:end] = ce.get_embeddings(sub.X)
        if start % (batch_size * 5) == 0 or end == n:
            print(f"    Embedded {end}/{n}", flush=True)
    return embs

def query_atlas(qry_embs, idx_healthy, idx_all, ref_disease_is_ad, ref_ct, k=50, batch_size=20000):
    q = np.ascontiguousarray(qry_embs, dtype=np.float32)
    faiss.normalize_L2(q)
    n = q.shape[0]
    sim_h = np.empty(n, dtype=np.float32)
    sim_a = np.empty(n, dtype=np.float32)
    frac_ad = np.empty(n, dtype=np.float32)
    top_ct = []
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        Dh, _ = idx_healthy.search(q[s:e], k)
        sim_h[s:e] = Dh.mean(axis=1)
        Da, Ia = idx_all.search(q[s:e], k)
        sim_a[s:e] = Da.mean(axis=1)
        frac_ad[s:e] = ref_disease_is_ad[Ia].mean(axis=1)
        for row in Ia:
            v, c = np.unique(ref_ct[row], return_counts=True)
            top_ct.append(v[np.argmax(c)])
    return sim_h, sim_a, frac_ad, np.array(top_ct)

def ols_disease_effect(df, y_col, dx_col, ref_dx, layer_col, umi_col, gene_col):
    # Pure numpy/scipy OLS: y ~ 1 + I(dx) + C(layer) + log1p(umi) + log1p(genes)
    sub = df[[y_col, dx_col, layer_col, umi_col, gene_col]].dropna().copy()
    y = sub[y_col].to_numpy(dtype=np.float64)
    dx_vals = [d for d in sorted(sub[dx_col].astype(str).unique()) if d != ref_dx]
    layers = sorted(sub[layer_col].astype(str).unique())[1:]
    cols = [np.ones(len(sub))]
    names = ["Intercept"]
    for d in dx_vals:
        cols.append((sub[dx_col].astype(str) == d).to_numpy(dtype=np.float64))
        names.append(f"dx_{d}")
    for l in layers:
        cols.append((sub[layer_col].astype(str) == l).to_numpy(dtype=np.float64))
        names.append(f"layer_{l}")
    cols.append(np.log1p(np.maximum(sub[umi_col].to_numpy(dtype=np.float64), 0.0)))
    names.append("log1p_umi")
    cols.append(np.log1p(np.maximum(sub[gene_col].to_numpy(dtype=np.float64), 0.0)))
    names.append("log1p_genes")
    X = np.column_stack(cols)
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(y) - X.shape[1]
    s2 = float(np.sum(resid ** 2) / max(dof, 1))
    cov = s2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tstat = beta / se
    from scipy.stats import t as tdist
    pval = 2.0 * tdist.sf(np.abs(tstat), df=max(dof, 1))
    out = {}
    for nm, b, s, ts, pv in zip(names, beta, se, tstat, pval):
        if nm.startswith("dx_") or nm in ("log1p_umi", "log1p_genes"):
            out[nm] = {"beta": round(float(b), 6), "se": round(float(s), 6), "t": round(float(ts), 2), "p": float(pv)}
    return out

def main():
    print("Loading Focused AD Atlas SCimilarity reference...", flush=True)
    ref_obs = pd.read_csv(REF_OBS_PATH)
    ref_emb = np.load(REF_EMB_PATH).astype(np.float32)
    faiss.normalize_L2(ref_emb)
    ref_dis = ref_obs["Disease"].astype(str).to_numpy()
    ref_ct = ref_obs["celltype"].astype(str).to_numpy()
    is_no = (ref_dis == "NO")
    is_ad = (ref_dis == "AD").astype(np.float32)
    print(f"Ref loaded: {ref_emb.shape}, NO={is_no.sum()}, AD={int(is_ad.sum())}", flush=True)

    # Build GPU-accelerated FAISS indices (RTX 5090 -> queries 350k spots against 1M ref in seconds!)
    idx_all = faiss.IndexFlatIP(ref_emb.shape[1])
    idx_all.add(ref_emb)
    idx_healthy = faiss.IndexFlatIP(ref_emb.shape[1])
    idx_healthy.add(np.ascontiguousarray(ref_emb[is_no]))
    print("FAISS indices built.", flush=True)

    ce = CellEmbedding(MODEL_DIR, use_gpu=True)
    summary = {}

    # =========================================================================
    # COHORT 1: GSE220442 Human MTG Visium (ALL 6 slices: 3 AD vs 3 Control)
    # =========================================================================
    print("\n=== COHORT 1: GSE220442 Human MTG (6 slices, 3 AD vs 3 Control) ===", flush=True)
    ad1 = sc.read_h5ad(os.path.join(AD_DATA_DIR, "GSE220442", "GSE220442_all6_visium.h5ad"))
    e1 = embed_scimilarity(ad1, ce, uppercase_genes=False)
    np.save(f"{OUT_DIR}/GSE220442_scimilarity_embs.npy", e1)
    sh1, sa1, fad1, ct1 = query_atlas(e1, idx_healthy, idx_all, is_ad, ref_ct, k=50)
    mods1 = compute_module_scores(ad1, uppercase_var=False)
    df1 = ad1.obs.copy()
    df1["sim_healthy_top50"] = sh1
    df1["sim_all_top50"] = sa1
    df1["frac_AD_top50"] = fad1
    df1["pred_ct"] = ct1
    if "nCount_Spatial" not in df1.columns:
        df1["nCount_Spatial"] = np.asarray(ad1.X.sum(axis=1)).ravel()
    if "nFeature_Spatial" not in df1.columns:
        df1["nFeature_Spatial"] = np.asarray((ad1.X > 0).sum(axis=1)).ravel()
    for c in mods1.columns:
        df1[c] = mods1[c].values
    df1.to_csv(f"{OUT_DIR}/GSE220442_spot_results.csv.gz", compression="gzip")

    # Reproducibility cross-check with R1 slice 2-8 (optional AD_with_average_similarity.h5ad)
    r1_h5 = os.environ.get("SCRET_AD_R1_CROSSCHECK_H5AD", os.path.join(AD_DATA_DIR, "AD_with_average_similarity.h5ad"))
    if os.path.exists(r1_h5):
        r1 = sc.read_h5ad(r1_h5, backed="r")
        s28 = df1[df1["slice_id"].astype(str) == "2-8"].copy()
        s28_idx = [i.split("_", 1)[1] if "_" in i else i for i in s28.index]
        r1_map = pd.Series(r1.obs["average_similarity"].values, index=r1.obs_names.astype(str))
        common_bc = [b for b in s28_idx if b in r1_map.index]
        if len(common_bc) > 100:
            s28_ser = pd.Series(s28["sim_healthy_top50"].values, index=s28_idx).loc[common_bc]
            r_chk, p_chk = spearmanr(s28_ser.values, r1_map.loc[common_bc].values)
            r_pear = float(np.corrcoef(s28_ser.values, r1_map.loc[common_bc].values)[0, 1])
            print(f"  [Cross-check vs R1 slice 2-8] n={len(common_bc)}, Pearson r={r_pear:.4f}, Spearman rho={r_chk:.4f}", flush=True)
            summary["GSE220442_r1_crosscheck"] = {"n": len(common_bc), "pearson_r": round(r_pear, 4), "spearman_rho": round(float(r_chk), 4)}
        r1.file.close()

    # Within-layer AD vs Control table (GSE220442)
    layer_rows1 = []
    for layer in sorted(df1["Layer"].astype(str).unique()):
        sub = df1[df1["Layer"].astype(str) == layer]
        ad_v = sub[sub["category"].astype(str) == "AD"]
        ct_v = sub[sub["category"].astype(str) == "control"]
        if len(ad_v) < 20 or len(ct_v) < 20: continue
        for metric in ["sim_healthy_top50", "frac_AD_top50", "mod_PIG_plaque", "mod_DAM_microglia", "mod_Reactive_Astro"]:
            u, p = mannwhitneyu(ad_v[metric], ct_v[metric], alternative="two-sided")
            # Sample-level means
            s_ad = ad_v.groupby("slice_id")[metric].mean()
            s_ct = ct_v.groupby("slice_id")[metric].mean()
            d_eff = (ad_v[metric].mean() - ct_v[metric].mean()) / np.sqrt(0.5 * (ad_v[metric].var() + ct_v[metric].var()) + 1e-12)
            layer_rows1.append({
                "cohort": "GSE220442_MTG", "layer": layer, "metric": metric,
                "n_AD": len(ad_v), "n_CT": len(ct_v),
                "mean_AD": round(float(ad_v[metric].mean()), 5),
                "mean_CT": round(float(ct_v[metric].mean()), 5),
                "diff_AD_minus_CT": round(float(ad_v[metric].mean() - ct_v[metric].mean()), 5),
                "cohens_d": round(float(d_eff), 4),
                "mwu_p": float(p),
                "slice_mean_AD": round(float(s_ad.mean()), 5),
                "slice_mean_CT": round(float(s_ct.mean()), 5),
                "slices_AD_gt_CT_all": bool(s_ad.min() > s_ct.max()) if d_eff > 0 else bool(s_ad.max() < s_ct.min()),
            })
    pd.DataFrame(layer_rows1).to_csv(f"{OUT_DIR}/GSE220442_within_layer_stats.csv", index=False)
    summary["GSE220442_ols_sim_healthy"] = ols_disease_effect(df1, "sim_healthy_top50", "category", "control", "Layer", "nCount_Spatial", "nFeature_Spatial")
    summary["GSE220442_ols_frac_AD"] = ols_disease_effect(df1, "frac_AD_top50", "category", "control", "Layer", "nCount_Spatial", "nFeature_Spatial")
    # Gray-matter-only OLS
    gm1 = df1[df1["Layer"].astype(str) != "White Matter"]
    summary["GSE220442_GM_ols_sim_healthy"] = ols_disease_effect(gm1, "sim_healthy_top50", "category", "control", "Layer", "nCount_Spatial", "nFeature_Spatial")
    summary["GSE220442_GM_ols_frac_AD"] = ols_disease_effect(gm1, "frac_AD_top50", "category", "control", "Layer", "nCount_Spatial", "nFeature_Spatial")
    print("  GSE220442 OLS sim_healthy:", summary["GSE220442_ols_sim_healthy"], flush=True)
    print("  GSE220442 OLS frac_AD:", summary["GSE220442_ols_frac_AD"], flush=True)
    print("  GSE220442 GM OLS frac_AD:", summary["GSE220442_GM_ols_frac_AD"], flush=True)

    # =========================================================================
    # COHORT 2: GSE233208 Human PFC Visium (ALL 39 slices + Braak / Plaque!)
    # =========================================================================
    print("\n=== COHORT 2: GSE233208 Human PFC (39 slices, Control/earlyAD/AD/AD_DS) ===", flush=True)
    ad2 = sc.read_h5ad(os.path.join(AD_DATA_DIR, "GSE233208", "GSE233208_human_pfc_visium.h5ad"))
    e2 = embed_scimilarity(ad2, ce, uppercase_genes=False)
    np.save(f"{OUT_DIR}/GSE233208_human_pfc_scimilarity_embs.npy", e2)
    sh2, sa2, fad2, ct2 = query_atlas(e2, idx_healthy, idx_all, is_ad, ref_ct, k=50)
    mods2 = compute_module_scores(ad2, uppercase_var=False)
    df2 = ad2.obs.copy()
    df2["sim_healthy_top50"] = sh2
    df2["sim_all_top50"] = sa2
    df2["frac_AD_top50"] = fad2
    df2["pred_ct"] = ct2
    for c in mods2.columns:
        df2[c] = mods2[c].values

    # Join donor neuropathology (TangleStage / PlaqueStage) from GSE233208_AD-DS_Cases.csv.gz
    cases = pd.read_csv(os.path.join(AD_DATA_DIR, "GSE233208", "GSE233208_AD-DS_Cases.csv.gz"))
    cases = cases.dropna(subset=["CaseNum"]).copy()
    cases["CaseYear_str"] = cases["CaseYear"].astype(str).str.replace(".0", "", regex=False).str.strip()
    cases["CaseNum_str"] = cases["CaseNum"].astype(str).str.replace(".0", "", regex=False).str.strip()
    cases_fcx = cases[cases["Region"].astype(str) == "FCX"].drop_duplicates(subset=["CaseYear_str", "CaseNum_str"])
    df2["CaseYear_str"] = df2["Case.Year"].astype(str).str.replace(".0", "", regex=False).str.strip()
    df2["CaseNum_str"] = df2["Case.Num"].astype(str).str.replace(".0", "", regex=False).str.strip()
    df2 = df2.merge(cases_fcx[["CaseYear_str", "CaseNum_str", "TangleStage", "PlaqueStage", "APoE", "PMI", "RIN", "NPDx1"]],
                    on=["CaseYear_str", "CaseNum_str"], how="left")
    df2.index = ad2.obs_names
    # Parse numeric Braak Tangle Stage (0..6) & Amyloid Plaque Stage (0/A/B/C -> 0..3)
    def parse_tangle(v):
        s = str(v).strip()
        if "Stage" in s:
            for ch in s:
                if ch.isdigit(): return float(ch)
        if s.isdigit(): return float(s)
        return np.nan
    def parse_plaque(v):
        s = str(v).strip().upper()
        for k, val in [("NONE", 0.0), ("STAGE 0", 0.0), ("STAGE A", 1.0), ("STAGE B", 2.0), ("STAGE C", 3.0)]:
            if k in s: return val
        return np.nan
    df2["braak_num"] = df2["TangleStage"].map(parse_tangle)
    df2["plaque_num"] = df2["PlaqueStage"].map(parse_plaque)
    df2.to_csv(f"{OUT_DIR}/GSE233208_human_pfc_spot_results.csv.gz", compression="gzip")

    # Within-layer Diagnosis comparison + sample-level neuropathology correlation
    layer_rows2 = []
    for layer in sorted(df2["annotation"].astype(str).unique()):
        sub = df2[df2["annotation"].astype(str) == layer]
        ct_v = sub[sub["Diagnosis"].astype(str) == "Control"]
        for dx in ["earlyAD", "AD", "AD_DS"]:
            ad_v = sub[sub["Diagnosis"].astype(str) == dx]
            if len(ad_v) < 20 or len(ct_v) < 20: continue
            for metric in ["sim_healthy_top50", "frac_AD_top50", "mod_PIG_plaque", "mod_DAM_microglia", "mod_Reactive_Astro"]:
                _, p = mannwhitneyu(ad_v[metric], ct_v[metric], alternative="two-sided")
                d_eff = (ad_v[metric].mean() - ct_v[metric].mean()) / np.sqrt(0.5 * (ad_v[metric].var() + ct_v[metric].var()) + 1e-12)
                s_ad = ad_v.groupby("Sample", observed=True)[metric].mean()
                s_ct = ct_v.groupby("Sample", observed=True)[metric].mean()
                _, p_slice = mannwhitneyu(s_ad, s_ct, alternative="two-sided") if (len(s_ad) >= 3 and len(s_ct) >= 3) else (np.nan, np.nan)
                layer_rows2.append({
                    "cohort": "GSE233208_PFC", "layer": layer, "comparison": f"{dx}_vs_Control", "metric": metric,
                    "n_dx": len(ad_v), "n_ct": len(ct_v),
                    "mean_dx": round(float(ad_v[metric].mean()), 5),
                    "mean_ct": round(float(ct_v[metric].mean()), 5),
                    "diff": round(float(ad_v[metric].mean() - ct_v[metric].mean()), 5),
                    "cohens_d": round(float(d_eff), 4),
                    "spot_mwu_p": float(p),
                    "n_slices_dx": len(s_ad), "n_slices_ct": len(s_ct),
                    "slice_mean_dx": round(float(s_ad.mean()), 5),
                    "slice_mean_ct": round(float(s_ct.mean()), 5),
                    "slice_mwu_p": float(p_slice),
                })
    pd.DataFrame(layer_rows2).to_csv(f"{OUT_DIR}/GSE233208_human_pfc_within_layer_stats.csv", index=False)

    # Sample-level summary (GM vs WM separately) + Braak/Plaque correlations!
    df2["is_WM"] = df2["annotation"].astype(str).str.startswith("WM")
    samp2 = df2.groupby(["Sample", "Diagnosis", "is_WM"], observed=True).agg(
        n_spots=("sim_healthy_top50", "size"),
        sim_healthy=("sim_healthy_top50", "mean"),
        sim_all=("sim_all_top50", "mean"),
        frac_AD=("frac_AD_top50", "mean"),
        mod_PIG=("mod_PIG_plaque", "mean"),
        mod_DAM=("mod_DAM_microglia", "mean"),
        mod_Astro=("mod_Reactive_Astro", "mean"),
        braak_num=("braak_num", "first"),
        plaque_num=("plaque_num", "first"),
        mean_umi=("nCount_Spatial", "mean"),
    ).reset_index()
    samp2.to_csv(f"{OUT_DIR}/GSE233208_human_pfc_slice_summary.csv", index=False)

    summary["GSE233208_PFC_ols_sim_healthy"] = ols_disease_effect(df2, "sim_healthy_top50", "Diagnosis", "Control", "annotation", "nCount_Spatial", "nFeature_Spatial")
    summary["GSE233208_PFC_ols_frac_AD"] = ols_disease_effect(df2, "frac_AD_top50", "Diagnosis", "Control", "annotation", "nCount_Spatial", "nFeature_Spatial")
    gm2 = df2[~df2["is_WM"]]
    summary["GSE233208_PFC_GM_ols_sim_healthy"] = ols_disease_effect(gm2, "sim_healthy_top50", "Diagnosis", "Control", "annotation", "nCount_Spatial", "nFeature_Spatial")
    summary["GSE233208_PFC_GM_ols_frac_AD"] = ols_disease_effect(gm2, "frac_AD_top50", "Diagnosis", "Control", "annotation", "nCount_Spatial", "nFeature_Spatial")

    # Donor/slice-level Braak & Plaque Spearman correlations in Gray Matter
    gm_samp = samp2[~samp2["is_WM"]].dropna(subset=["braak_num"])
    if len(gm_samp) >= 5:
        for met in ["sim_healthy", "frac_AD", "mod_PIG"]:
            r_b, p_b = spearmanr(gm_samp[met], gm_samp["braak_num"])
            summary[f"GSE233208_PFC_GM_braak_corr_{met}"] = {"n_slices": int(len(gm_samp)), "rho": round(float(r_b), 4), "p": float(p_b)}
    gm_samp_p = samp2[~samp2["is_WM"]].dropna(subset=["plaque_num"])
    if len(gm_samp_p) >= 5:
        for met in ["sim_healthy", "frac_AD", "mod_PIG"]:
            r_p, p_p = spearmanr(gm_samp_p[met], gm_samp_p["plaque_num"])
            summary[f"GSE233208_PFC_GM_plaque_corr_{met}"] = {"n_slices": int(len(gm_samp_p)), "rho": round(float(r_p), 4), "p": float(p_p)}
    print("  GSE233208 PFC GM OLS sim_healthy:", summary["GSE233208_PFC_GM_ols_sim_healthy"], flush=True)
    print("  GSE233208 PFC GM OLS frac_AD:", summary["GSE233208_PFC_GM_ols_frac_AD"], flush=True)

    # =========================================================================
    # COHORT 3: GSE233208 Mouse 5xFAD Cross-Species Visium (80 slices, 4 ages)
    # =========================================================================
    print("\n=== COHORT 3: GSE233208 Mouse 5xFAD Cross-Species (80 slices, 4mo/6mo/8mo/12mo) ===", flush=True)
    ad3 = sc.read_h5ad(os.path.join(AD_DATA_DIR, "GSE233208", "GSE233208_5xfad_visium.h5ad"))
    e3 = embed_scimilarity(ad3, ce, uppercase_genes=True)
    np.save(f"{OUT_DIR}/GSE233208_5xfad_scimilarity_embs.npy", e3)
    sh3, sa3, fad3, ct3 = query_atlas(e3, idx_healthy, idx_all, is_ad, ref_ct, k=50)
    mods3 = compute_module_scores(ad3, uppercase_var=True)
    df3 = ad3.obs.copy()
    df3["sim_healthy_top50"] = sh3
    df3["sim_all_top50"] = sa3
    df3["frac_AD_top50"] = fad3
    df3["pred_ct"] = ct3
    for c in mods3.columns:
        df3[c] = mods3[c].values
    df3.to_csv(f"{OUT_DIR}/GSE233208_5xfad_spot_results.csv.gz", compression="gzip")

    # Within-region x Age 5xFAD vs WT comparisons!
    rows3 = []
    for age in ["4mo", "6mo", "8mo", "12mo"]:
        for reg in sorted(df3["annotation"].astype(str).unique()):
            sub = df3[(df3["Age"].astype(str) == age) & (df3["annotation"].astype(str) == reg)]
            v5 = sub[sub["Condition"].astype(str) == "5X"]
            vw = sub[sub["Condition"].astype(str) == "WT"]
            if len(v5) < 30 or len(vw) < 30: continue
            for metric in ["sim_healthy_top50", "frac_AD_top50", "mod_PIG_plaque", "mod_DAM_microglia"]:
                _, p = mannwhitneyu(v5[metric], vw[metric], alternative="two-sided")
                d_eff = (v5[metric].mean() - vw[metric].mean()) / np.sqrt(0.5 * (v5[metric].var() + vw[metric].var()) + 1e-12)
                s5 = v5.groupby("SAMPLE")[metric].mean()
                sw = vw.groupby("SAMPLE")[metric].mean()
                _, p_sl = mannwhitneyu(s5, sw, alternative="two-sided") if (len(s5) >= 3 and len(sw) >= 3) else (np.nan, np.nan)
                rows3.append({
                    "cohort": "GSE233208_5xFAD", "age": age, "region": reg, "metric": metric,
                    "n_5X": len(v5), "n_WT": len(vw),
                    "mean_5X": round(float(v5[metric].mean()), 5),
                    "mean_WT": round(float(vw[metric].mean()), 5),
                    "diff_5X_minus_WT": round(float(v5[metric].mean() - vw[metric].mean()), 5),
                    "cohens_d": round(float(d_eff), 4),
                    "spot_mwu_p": float(p),
                    "n_slices_5X": len(s5), "n_slices_WT": len(sw),
                    "slice_mean_5X": round(float(s5.mean()), 5),
                    "slice_mean_WT": round(float(sw.mean()), 5),
                    "slice_mwu_p": float(p_sl),
                })
    pd.DataFrame(rows3).to_csv(f"{OUT_DIR}/GSE233208_5xfad_within_region_age_stats.csv", index=False)
    for age in ["4mo", "6mo", "8mo", "12mo"]:
        sub_a = df3[df3["Age"].astype(str) == age]
        summary[f"GSE233208_5xFAD_{age}_ols_sim_healthy"] = ols_disease_effect(sub_a, "sim_healthy_top50", "Condition", "WT", "annotation", "nCount_Spatial", "nFeature_Spatial")
        summary[f"GSE233208_5xFAD_{age}_ols_frac_AD"] = ols_disease_effect(sub_a, "frac_AD_top50", "Condition", "WT", "annotation", "nCount_Spatial", "nFeature_Spatial")
    print("  5xFAD 12mo OLS sim_healthy:", summary["GSE233208_5xFAD_12mo_ols_sim_healthy"], flush=True)
    print("  5xFAD 12mo OLS frac_AD:", summary["GSE233208_5xFAD_12mo_ols_frac_AD"], flush=True)

    with open(f"{OUT_DIR}/ad_public_validation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nALL_AD_PUBLIC_VALIDATION_DONE", flush=True)

if __name__ == "__main__":
    main()
