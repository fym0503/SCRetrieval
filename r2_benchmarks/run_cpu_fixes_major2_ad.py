import os, sys, json
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.environ.get("SCRET_DATA_DIR", os.path.join(REPO_ROOT, "data"))
sys.path.insert(0, os.path.join(REPO_ROOT, "quantitative_metrics"))
import numpy as np, pandas as pd, anndata as ad, faiss
from scipy.stats import spearmanr, mannwhitneyu, wilcoxon
from metrics import evaluate_ranked_results, top_k_vote_accuracy

# =============================================================================
# PART 1: Major 2 — ALL 16 modified rows with exact official MAP@50 + 14-Gini Fairness
# =============================================================================
def gini_coef(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0 or np.all(x == 0): return 0.0
    x = np.sort(x); n = len(x); idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)

def ct_gini(scores, labels):
    s = pd.Series(scores).groupby(labels).mean().dropna().to_numpy(dtype=np.float64)
    return gini_coef(s)

def compute_all_official(qry_ct, ret_ct, ret_ba, ref_ct, ref_ba, k=50):
    ret_ct_k = ret_ct[:, :k]; ret_ba_k = ret_ba[:, :k]
    matches = (ret_ct_k == qry_ct[:, None])
    N = len(qry_ct)
    vote_list, _ = top_k_vote_accuracy(list(qry_ct), ret_ct_k.tolist(), k=k)
    vote_scores = np.asarray(vote_list, dtype=np.float64)
    avg_scores = matches.mean(axis=1).astype(np.float64)
    cum_hits = np.cumsum(matches, axis=1)
    ranks = np.arange(1, k + 1, dtype=np.float64)[None, :]
    n_hits = matches.sum(axis=1)
    map_scores = np.where(n_hits > 0, ((cum_hits / ranks) * matches).sum(axis=1) / np.maximum(n_hits, 1), 0.0)
    first_hit = np.argmax(matches, axis=1)
    has_hit = matches.any(axis=1)
    mrr_scores = np.where(has_hit, 1.0 / (first_hit + 1.0), 0.0)
    res = evaluate_ranked_results(qry_ct, ret_ct_k, ret_ba_k, ref_ct, ref_ba, k=k, alpha=0.5)
    ndcg_scores = np.asarray(res["ndcg_scores"], dtype=np.float64)
    ent_scores = np.asarray(res["normalized_entropy_scores"], dtype=np.float64)
    andcg_scores = np.asarray(res["alpha_ndcg_scores"], dtype=np.float64)
    celltype_mean = float(np.mean([
        np.mean(vote_scores), np.mean(avg_scores), np.mean(map_scores),
        float(res["ndcg_mean"]), np.mean(mrr_scores)
    ]))
    batch_mean = float(0.5 * (float(res["normalized_entropy_mean"]) + float(res["alpha_ndcg_mean"])))
    ginis = []
    for arr in [vote_scores, avg_scores, map_scores, ndcg_scores, mrr_scores, ent_scores, andcg_scores]:
        ginis.append(gini_coef(arr))
        ginis.append(ct_gini(arr, qry_ct))
    fairness = float(1.0 - np.mean(ginis))
    return {
        "vote_acc": round(float(np.mean(vote_scores)), 4),
        "avg_acc": round(float(np.mean(avg_scores)), 4),
        "map50": round(float(np.mean(map_scores)), 4),
        "ndcg50": round(float(res["ndcg_mean"]), 4),
        "mrr50": round(float(np.mean(mrr_scores)), 4),
        "acc_official_map": round(celltype_mean, 4),
        "norm_entropy": round(float(res["normalized_entropy_mean"]), 4),
        "alpha_ndcg": round(float(res["alpha_ndcg_mean"]), 4),
        "div_official": round(batch_mean, 4),
        "fair_official": round(fairness, 4),
    }

def run_job(kind, ref_h5ad, qry_h5ad, p1, p2, bcol):
    ref = ad.read_h5ad(ref_h5ad, backed="r")
    qry = ad.read_h5ad(qry_h5ad, backed="r")
    b = bcol if bcol in ref.obs.columns else ("donor_id" if "donor_id" in ref.obs.columns else ref.obs.columns[0])
    ref_ct = ref.obs["cell_type"].astype(str).to_numpy()
    ref_ba = ref.obs[b].astype(str).to_numpy()
    qry_ct = qry.obs["cell_type"].astype(str).to_numpy()
    if kind == "cf":
        df = pd.read_csv(p1, sep="\t", usecols=["cell"] + [f"n{i}" for i in range(1, 51)])
        neigh_ids = df[[f"n{i}" for i in range(1, 51)]].to_numpy(dtype=str)
        ref_names = ref.obs_names.astype(str).to_numpy()
        ct_map = dict(zip(ref_names, ref_ct)); ba_map = dict(zip(ref_names, ref_ba))
        ret_ct = np.vectorize(ct_map.get)(neigh_ids); ret_ba = np.vectorize(ba_map.get)(neigh_ids)
    else:
        re = np.load(p1).astype(np.float32); qe = np.load(p2).astype(np.float32)
        faiss.normalize_L2(re); faiss.normalize_L2(qe)
        quantizer = faiss.IndexFlatL2(re.shape[1])
        index = faiss.IndexIVFFlat(quantizer, re.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
        index.train(re); index.add(re); index.nprobe = 4
        _, I = index.search(qe, 50)
        ret_ct = ref_ct[I]; ret_ba = ref_ba[I]
    return compute_all_official(qry_ct, ret_ct, ret_ba, ref_ct, ref_ba, k=50)

D = DATA_ROOT
F = os.environ.get("SCRET_FIXED_TM_DIR", os.path.join(REPO_ROOT, "results", "fixed_tm"))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))

jobs = [
    ("Cerebellum-dev", "CellFishing.jl", "cf",  f"{D}/Cerebellum-dev/human.h5ad", f"{D}/Cerebellum-dev/mouse.h5ad", f"{F}/Cerebellum-dev/cellfishing_h2m/neighbors_index_100.tsv", None, "assay"),
    ("Cerebellum-dev", "scVI",           "emb", f"{D}/Cerebellum-dev/human.h5ad", f"{D}/Cerebellum-dev/mouse.h5ad", f"{F}/Cerebellum-dev/human_ref_scvi.npy", f"{F}/Cerebellum-dev/mouse_qry_scvi.npy", "assay"),
    ("Cerebellum-dev", "LDVAE",          "emb", f"{D}/Cerebellum-dev/human.h5ad", f"{D}/Cerebellum-dev/mouse.h5ad", f"{F}/Cerebellum-dev/human_ref_linearscvi.npy", f"{F}/Cerebellum-dev/mouse_qry_linearscvi.npy", "assay"),
    ("Muscle-Aging",   "CellFishing.jl", "cf",  f"{D}/Muscle-Aging/human.h5ad",   f"{D}/Muscle-Aging/mouse.h5ad",   f"{F}/Muscle-Aging/cellfishing/neighbors_index_100.tsv", None, "assay"),
    ("Muscle-Aging",   "scVI",           "emb", f"{D}/Muscle-Aging/human.h5ad",   f"{D}/Muscle-Aging/mouse.h5ad",   f"{F}/Muscle-Aging/human_ref_scvi.npy", f"{F}/Muscle-Aging/mouse_qry_scvi.npy", "assay"),
    ("Muscle-Aging",   "LDVAE",          "emb", f"{D}/Muscle-Aging/human.h5ad",   f"{D}/Muscle-Aging/mouse.h5ad",   f"{F}/Muscle-Aging/human_ref_linearscvi.npy", f"{F}/Muscle-Aging/mouse_qry_linearscvi.npy", "assay"),
    ("Muscle-Aging",   "CellBlast",      "emb", f"{D}/Muscle-Aging/human.h5ad",   f"{D}/Muscle-Aging/mouse.h5ad",   f"{F}/Muscle-Aging/human_ref_cellblast.npy", f"{F}/Muscle-Aging/mouse_qry_cellblast.npy", "assay"),
    ("Limb-Embryo",    "CellFishing.jl", "cf",  f"{D}/Limb-Embryo/sc_hindlimb.h5ad", f"{D}/Limb-Embryo/st_hindlimb.h5ad", f"{F}/Limb-Embryo/cellfishing/neighbors_index_100.tsv", None, "donor_id"),
    ("Limb-Embryo",    "scVI",           "emb", f"{D}/Limb-Embryo/sc_hindlimb.h5ad", f"{D}/Limb-Embryo/st_hindlimb.h5ad", f"{F}/Limb-Embryo/sc_ref_scvi.npy", f"{F}/Limb-Embryo/st_qry_scvi.npy", "donor_id"),
    ("Limb-Embryo",    "LDVAE",          "emb", f"{D}/Limb-Embryo/sc_hindlimb.h5ad", f"{D}/Limb-Embryo/st_hindlimb.h5ad", f"{F}/Limb-Embryo/sc_ref_linearscvi.npy", f"{F}/Limb-Embryo/st_qry_linearscvi.npy", "donor_id"),
    ("Arterial-Aorta", "CellFishing.jl", "cf",  f"{D}/Arterial-Aortia/aorta_sc.h5ad", f"{D}/Arterial-Aortia/aorta_st.h5ad", f"{F}/Arterial-Aorta_cellfishing_sorted/neighbors_index_100.tsv", None, "donor_id"),
    ("Arterial-Aorta", "scVI",           "emb", f"{D}/Arterial-Aortia/aorta_sc.h5ad", f"{D}/Arterial-Aortia/aorta_st.h5ad", f"{F}/Arterial-Aortia/sc_ref_scvi.npy", f"{F}/Arterial-Aortia/st_qry_scvi.npy", "donor_id"),
    ("Arterial-Aorta", "LDVAE",          "emb", f"{D}/Arterial-Aortia/aorta_sc.h5ad", f"{D}/Arterial-Aortia/aorta_st.h5ad", f"{F}/Arterial-Aortia/sc_ref_linearscvi.npy", f"{F}/Arterial-Aortia/st_qry_linearscvi.npy", "donor_id"),
    ("Arterial-RCA",   "CellFishing.jl", "cf",  f"{D}/Arterial-RCA/right_coronary_artery_sc.h5ad", f"{D}/Arterial-RCA/right_coronary_artery_st.h5ad", f"{F}/Arterial-RCA_cellfishing_sorted/neighbors_index_100.tsv", None, "donor_id"),
    ("Arterial-RCA",   "scVI",           "emb", f"{D}/Arterial-RCA/right_coronary_artery_sc.h5ad", f"{D}/Arterial-RCA/right_coronary_artery_st.h5ad", f"{F}/Arterial-RCA/sc_ref_scvi.npy", f"{F}/Arterial-RCA/st_qry_scvi.npy", "donor_id"),
    ("Arterial-RCA",   "LDVAE",          "emb", f"{D}/Arterial-RCA/right_coronary_artery_sc.h5ad", f"{D}/Arterial-RCA/right_coronary_artery_st.h5ad", f"{F}/Arterial-RCA/sc_ref_linearscvi.npy", f"{F}/Arterial-RCA/st_qry_linearscvi.npy", "donor_id"),
]

print("=== PART 1: ALL 16 OFFICIAL MAP@50 + 14-GINI FAIRNESS ===", flush=True)
rows = []
for ds, meth, kind, rh, qh, p1, p2, bc in jobs:
    res = run_job(kind, rh, qh, p1, p2, bc)
    res["dataset"] = ds; res["method"] = meth
    rows.append(res)
    print(ds, meth, res, flush=True)

out1 = os.path.join(RESULTS_ROOT, "minor4_diversity", "post_fix_all16_official_map_fairness.csv")
os.makedirs(os.path.dirname(out1), exist_ok=True)
pd.DataFrame(rows).to_csv(out1, index=False)

# =============================================================================
# PART 2: R3 AD Validation — Per-slice within-layer rho + Slice-clustered OLS SEs
# =============================================================================
print("\n=== PART 2: AD SLICE-LEVEL & CLUSTER-ROBUST STATS ===", flush=True)
import statsmodels.api as sm
ad_res = os.environ.get("SCRET_AD_RESULTS_DIR", os.path.join(RESULTS_ROOT, "ad_validation"))

def fit_cluster_ols(df, ycol, dx_col, ref_dx, layer_col, slice_col, umi_col, gene_col):
    sub = df[[ycol, dx_col, layer_col, slice_col, umi_col, gene_col]].dropna().copy()
    sub["log_umi"] = np.log1p(sub[umi_col].astype(float))
    sub["log_genes"] = np.log1p(sub[gene_col].astype(float))
    dx_cats = [c for c in sorted(sub[dx_col].astype(str).unique()) if c != ref_dx]
    X = pd.DataFrame(index=sub.index)
    for c in dx_cats:
        X[f"dx_{c}"] = (sub[dx_col].astype(str) == c).astype(float)
    X["log_umi"] = sub["log_umi"]
    X["log_genes"] = sub["log_genes"]
    ldum = pd.get_dummies(sub[layer_col].astype(str), drop_first=True, dtype=float)
    X = pd.concat([X, ldum], axis=1)
    X = sm.add_constant(X)
    y = sub[ycol].astype(float)
    mod_naive = sm.OLS(y, X).fit()
    mod_cl = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": sub[slice_col].astype(str)})
    out = {}
    for c in dx_cats:
        k = f"dx_{c}"
        out[k] = {
            "beta": round(float(mod_cl.params[k]), 6),
            "naive_t": round(float(mod_naive.tvalues[k]), 2),
            "naive_p": float(mod_naive.pvalues[k]),
            "cluster_t": round(float(mod_cl.tvalues[k]), 2),
            "cluster_p": float(mod_cl.pvalues[k]),
            "n_spots": int(len(sub)),
            "n_slices": int(sub[slice_col].nunique()),
        }
    return out

def per_slice_within_layer_rho(df, slice_col, grp_col, layer_col, metric_col, ycol="sim_healthy_top50", gm_mask=None):
    sub = df.copy()
    if gm_mask is not None:
        sub = sub[gm_mask].copy()
    recs = []
    for sid, g in sub.groupby(slice_col):
        grp = str(g[grp_col].iloc[0])
        # residualize within layer inside this slice!
        y_res = g[ycol] - g.groupby(layer_col)[ycol].transform("mean")
        m_res = g[metric_col] - g.groupby(layer_col)[metric_col].transform("mean")
        ok = np.isfinite(y_res) & np.isfinite(m_res)
        if ok.sum() < 20: continue
        r, p = spearmanr(y_res[ok], m_res[ok])
        recs.append({"slice": str(sid), "group": grp, "metric": metric_col, "rho": float(r), "p": float(p), "n_spots": int(ok.sum())})
    return pd.DataFrame(recs)

ad_summary = {}

# 1. MTG
mtg = pd.read_csv(f"{ad_res}/GSE220442_spot_results.csv.gz", index_col=0, low_memory=False)
mtg_gm = ~mtg["Layer"].astype(str).isin(["White Matter", "Noise"])
ad_summary["MTG_GM_strict_L1_L6"] = fit_cluster_ols(mtg[mtg_gm], "sim_healthy_top50", "category", "control", "Layer", "slice_id", "nCount_Spatial", "nFeature_Spatial")
mtg_rho_pig = per_slice_within_layer_rho(mtg[mtg_gm], "slice_id", "category", "Layer", "mod_PIG_plaque")
mtg_rho_dam = per_slice_within_layer_rho(mtg[mtg_gm], "slice_id", "category", "Layer", "mod_DAM_microglia")

# 2. PFC
pfc = pd.read_csv(f"{ad_res}/GSE233208_human_pfc_spot_results.csv.gz", low_memory=False)
pfc_gm = ~pfc["annotation"].astype(str).str.startswith("WM")
ad_summary["PFC_GM"] = fit_cluster_ols(pfc[pfc_gm], "sim_healthy_top50", "Diagnosis", "Control", "annotation", "Sample", "nCount_Spatial", "nFeature_Spatial")
pfc_curated = pfc.copy()
tbl_s1_path = os.path.join(ad_res, "miyoshi_table_s1.csv")
if not os.path.isfile(tbl_s1_path):
    tbl_s1_path = os.path.join(REPO_ROOT, "results", "source_data", "r2_summaries", "miyoshi_table_s1.csv")
if os.path.isfile(tbl_s1_path):
    t1 = pd.read_csv(tbl_s1_path)
    if {"Seq.ID", "Case.Year", "Case.Num"}.issubset(t1.columns):
        donor_map = dict(zip(
            t1["Seq.ID"].astype(str).str.strip(),
            t1["Case.Year"].astype(str).str.strip() + "_" + t1["Case.Num"].astype(str).str.strip(),
        ))
        pfc_curated["donor_id"] = pfc_curated["Sample"].astype(str).str.strip().map(donor_map).fillna(pfc_curated["Sample"].astype(str))
    elif {"Sample", "Donor_ID"}.issubset(t1.columns):
        pfc_curated["donor_id"] = pfc_curated["Sample"].astype(str).map(dict(zip(t1["Sample"].astype(str), t1["Donor_ID"].astype(str)))).fillna(pfc_curated["Sample"].astype(str))
    else:
        pfc_curated["donor_id"] = pfc_curated["Sample"].astype(str)
    if {"Seq.ID", "Diagnosis"}.issubset(t1.columns):
        dx_map = dict(zip(t1["Seq.ID"].astype(str).str.strip(), t1["Diagnosis"].astype(str).str.strip()))
        mapped_dx = pfc_curated["Sample"].astype(str).str.strip().map(dx_map)
        if mapped_dx.notna().all():
            pfc_curated["Diagnosis"] = mapped_dx
else:
    pfc_curated["donor_id"] = pfc_curated["Sample"].astype(str)
ad_summary["PFC_GM_donor_cluster"] = fit_cluster_ols(pfc_curated[pfc_gm], "sim_healthy_top50", "Diagnosis", "Control", "annotation", "donor_id", "nCount_Spatial", "nFeature_Spatial")
pfc_rho_pig = per_slice_within_layer_rho(pfc_curated[pfc_gm], "Sample", "Diagnosis", "annotation", "mod_PIG_plaque")
pfc_rho_dam = per_slice_within_layer_rho(pfc_curated[pfc_gm], "Sample", "Diagnosis", "annotation", "mod_DAM_microglia")

# 3. Mouse 5xFAD (all 4 ages: 4, 6, 8, 12)
m = pd.read_csv(f"{ad_res}/GSE233208_5xfad_spot_results.csv.gz", low_memory=False)
m_gm = ~m["annotation"].astype(str).str.startswith("WM")
m_rho_list = []
for age in ["4mo", "6mo", "8mo", "12mo"]:
    ma = m[m["Age"].astype(str) == age]
    ad_summary[f"5xFAD_{age}_ALL"] = fit_cluster_ols(ma, "sim_healthy_top50", "Condition", "WT", "annotation", "SAMPLE", "nCount_Spatial", "nFeature_Spatial")
    ad_summary[f"5xFAD_{age}_GM"] = fit_cluster_ols(ma[~ma["annotation"].astype(str).str.startswith("WM")], "sim_healthy_top50", "Condition", "WT", "annotation", "SAMPLE", "nCount_Spatial", "nFeature_Spatial")
    for met in ["mod_PIG_plaque", "mod_DAM_microglia"]:
        df_r = per_slice_within_layer_rho(ma[~ma["annotation"].astype(str).str.startswith("WM")], "SAMPLE", "Condition", "annotation", met)
        df_r["age"] = age
        m_rho_list.append(df_r)
        wt_v = df_r[df_r["group"] == "WT"]["rho"].values
        xf_v = df_r[df_r["group"] != "WT"]["rho"].values
        u, p_mwu = mannwhitneyu(xf_v, wt_v, alternative="less")
        ad_summary[f"5xFAD_{age}_per_slice_{met}"] = {
            "median_WT": round(float(np.median(wt_v)), 4),
            "median_5X": round(float(np.median(xf_v)), 4),
            "mean_WT": round(float(np.mean(wt_v)), 4),
            "mean_5X": round(float(np.mean(xf_v)), 4),
            "slice_mwu_p_onesided": float(p_mwu),
            "slice_mwu_p_twosided": float(mannwhitneyu(xf_v, wt_v, alternative="two-sided")[1]),
            "n_WT": int(len(wt_v)), "n_5X": int(len(xf_v)),
        }

per_slice_all = pd.concat([
    mtg_rho_pig.assign(cohort="MTG", age="NA"),
    mtg_rho_dam.assign(cohort="MTG", age="NA"),
    pfc_rho_pig.assign(cohort="PFC", age="NA"),
    pfc_rho_dam.assign(cohort="PFC", age="NA"),
] + [d.assign(cohort="5xFAD") for d in m_rho_list], ignore_index=True)

per_slice_all.to_csv(f"{ad_res}/per_slice_within_layer_rho.csv", index=False)
with open(f"{ad_res}/ad_slice_clustered_summary.json", "w") as f:
    json.dump(ad_summary, f, indent=2)
print(json.dumps(ad_summary, indent=2))
print("CPU_FIXES_ALL_DONE", flush=True)
