#!/usr/bin/env python3
"""
Clean 4-model evaluation of Lieber Institute Visium_SPG_AD (Kwon et al., GEN Biotechnology 2023)
against our exact 1,035,180-cell Focused AD Atlas (429,588 healthy NO reference cells).
Evaluates:
  - SCimilarity (annotation_model_v1, mean cos=0.999976 verified)
  - CellPLM (20231027_85M, mean cos=0.997805 verified)
  - Geneformer V1 (gf-12L-30M-i2048)
  - scGPT (wanglab/scGPT-human)
All evaluated against on-slide co-registered physical anti-Abeta (NAbeta/PAbeta) and
anti-pTau (NpTau/PpTau) immunofluorescence microscopy + DAPI (NDAPI/PDAPI) + cell2location.
"""
import os, json
import numpy as np, pandas as pd, anndata as ad, scanpy as sc, scipy.sparse as sp
from scipy.stats import spearmanr, mannwhitneyu, wilcoxon

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
SPG_DIR = os.environ.get("SCRET_SPG_DIR", os.path.join(RESULTS_ROOT, "visium_spg_ad"))
os.makedirs(SPG_DIR, exist_ok=True)

a = ad.read_h5ad(os.path.join(SPG_DIR, "visium_spg_ad.h5ad"))
a.var_names_make_unique()
sc.pp.normalize_total(a, target_sum=1e4)
sc.pp.log1p(a)

PIG = ["APOE","C1QA","C1QB","C1QC","CTSD","CTSS","TYROBP","TREM2","CD74","HLA-DRA","HLA-DRB1","B2M","FTL","FTH1","GPNMB","SPP1","GFAP","VIM","CLU","CST3","PSAP","GRN","SERPINA3","ITGB2","LAPTM5"]
DAM = ["TREM2","TYROBP","APOE","SPP1","GPNMB","ITGAX","CLEC7A","CST7","LPL","CD9","CD63","CTSB","CTSD","CTSL","FTH1","B2M","C1QA","C1QB","C1QC","AIF1"]
ASTRO = ["GFAP","VIM","CLU","SERPINA3","CD44","OSMR","CHI3L1","C3","S100B","AQP4","APOE","CRYAB","HSPB1","MT1E","MT2A"]

obs = pd.read_csv(os.path.join(SPG_DIR, "spg_coldata.csv.gz"), low_memory=False)
for name, glist in [("mod_PIG", PIG), ("mod_DAM", DAM), ("mod_Astro", ASTRO)]:
    pres = [g for g in glist if g in a.var_names]
    X = a[:, pres].X.toarray() if sp.issparse(a[:, pres].X) else a[:, pres].X
    obs[name] = X.mean(axis=1).astype(np.float32)

obs["is_WM"] = (obs["BayesSpace_harmony_k07"] == 7)
obs["slide"] = obs["sample_id"].astype(str).str.split("_").str[0]
c2l_cols = ["c2l_ast", "c2l_ex", "c2l_in", "c2l_mic", "c2l_oli", "c2l_opc"]

keep_cols = [
    "key","sample_id","slide","subject","diagnosis","braak","cerad",
    "pxl_col_in_fullres","pxl_row_in_fullres","sum_umi","sum_gene",
    "BayesSpace_harmony_k07","is_WM","path_groups","NAbeta","PAbeta",
    "NpTau","PpTau","NDAPI","PDAPI","mod_PIG","mod_DAM","mod_Astro"
] + c2l_cols
export_df = obs[keep_cols].copy()

summary = {}
ad_gm_base = obs[(obs["diagnosis"] == "AD") & (~obs["is_WM"])].copy()
ad_gm_base["sl_dom"] = ad_gm_base["sample_id"].astype(str) + "__" + ad_gm_base["BayesSpace_harmony_k07"].astype(str)
pig_dom = ad_gm_base["mod_PIG"] - ad_gm_base.groupby("sl_dom")["mod_PIG"].transform("mean")
r_pig_ab, p_pig_ab = spearmanr(pig_dom, ad_gm_base["PAbeta"])
r_pig_tau, p_pig_tau = spearmanr(pig_dom, ad_gm_base["PpTau"])
pig_sl_ab = [
    spearmanr(g["mod_PIG"] - g.groupby("BayesSpace_harmony_k07")["mod_PIG"].transform("mean"), g["PAbeta"])[0]
    for _, g in ad_gm_base.groupby("sample_id")
]
print(f"=== BENCHMARK: Canonical PIG module vs physical IF (AD GM, n={len(ad_gm_base)}) ===")
print(f"  Pooled dom-adj PIG vs raw PAbeta: rho={r_pig_ab:+.4f} (P={p_pig_ab:.2e}), per-slice median={np.median(pig_sl_ab):+.4f} (pos {(np.array(pig_sl_ab)>0).sum()}/7)")
print(f"  Pooled dom-adj PIG vs raw PpTau : rho={r_pig_tau:+.4f} (P={p_pig_tau:.2e})")
summary["canonical_PIG_benchmark"] = {
    "pooled_PAbeta_rho": round(float(r_pig_ab), 4),
    "pooled_PAbeta_p": float(p_pig_ab),
    "perslice_PAbeta_med": round(float(np.median(pig_sl_ab)), 4),
    "perslice_PAbeta_pos": int((np.array(pig_sl_ab) > 0).sum()),
    "pooled_PpTau_rho": round(float(r_pig_tau), 4),
    "pooled_PpTau_p": float(p_pig_tau),
}

for m in ["scimilarity", "cellplm", "geneformer", "scgpt"]:
    p = os.path.join(SPG_DIR, f"spg_{m}_scores.npz")
    if not os.path.exists(p):
        continue
    z = np.load(p, allow_pickle=True)
    export_df[f"sim_{m}"] = z["sim_healthy_top50"].astype(np.float32)
    export_df[f"fracAD_{m}"] = z["frac_AD_top50"].astype(np.float32)

    df = obs.copy()
    df["sim_h"] = z["sim_healthy_top50"].astype(np.float64)
    df["frac_ad"] = z["frac_AD_top50"].astype(np.float64)

    gm_gt = sum(g[~g["is_WM"]]["sim_h"].mean() > g[g["is_WM"]]["sim_h"].mean() for _, g in df.groupby("sample_id"))

    ag = df[(df["diagnosis"] == "AD") & (~df["is_WM"])].copy()
    ag["sl_dom"] = ag["sample_id"].astype(str) + "__" + ag["BayesSpace_harmony_k07"].astype(str)
    ag_grp = ag.groupby("sl_dom")["sim_h"]
    ag["sim_dom"] = ag["sim_h"] - ag_grp.transform("mean")
    ag["sim_z"] = ag["sim_dom"] / ag_grp.transform("std").replace(0, np.nan)
    ag["frac_dom"] = ag["frac_ad"] - ag.groupby("sl_dom")["frac_ad"].transform("mean")
    ag["pig_dom"] = ag["mod_PIG"] - ag.groupby("sl_dom")["mod_PIG"].transform("mean")
    ag["log_umi"] = np.log1p(ag["sum_umi"].astype(float))
    ag["log_gene"] = np.log1p(ag["sum_gene"].astype(float))

    covs_d = ["log_umi", "log_gene"]
    covs_f = c2l_cols + ["log_umi", "log_gene", "PDAPI"]
    valid = ag.dropna(subset=covs_f + ["sim_h", "PAbeta", "PpTau", "NAbeta", "NpTau"]).copy()
    dm_f = valid[["sim_h", "mod_PIG"] + covs_f] - valid.groupby("sl_dom")[["sim_h", "mod_PIG"] + covs_f].transform("mean")
    Xd = dm_f[covs_d].to_numpy(float)
    Xf = dm_f[covs_f].to_numpy(float)
    y_s = dm_f["sim_h"].to_numpy(float)
    valid["sim_dadj"] = y_s - Xd @ np.linalg.lstsq(Xd, y_s, rcond=None)[0]
    valid["sim_fadj"] = y_s - Xf @ np.linalg.lstsq(Xf, y_s, rcond=None)[0]
    v_grp_d = valid.groupby("sl_dom")["sim_dadj"]
    valid["sim_dadj_z"] = (valid["sim_dadj"] - v_grp_d.transform("mean")) / v_grp_d.transform("std").replace(0, np.nan)

    # Two-sided Mann-Whitney U tests comparing high-plaque (>5% Abeta) vs unstained (0%) AD GM spots
    m0_all, m5_all = (ag["PAbeta"] == 0), (ag["PAbeta"] > 0.05)
    m0_val, m5_val = (valid["PAbeta"] == 0), (valid["PAbeta"] > 0.05)
    abeta_gt5_z_p = float(mannwhitneyu(ag.loc[m5_all, "sim_z"].dropna(), ag.loc[m0_all, "sim_z"].dropna(), alternative="two-sided").pvalue)
    abeta_gt5_dom_p = float(mannwhitneyu(ag.loc[m5_all, "sim_dom"], ag.loc[m0_all, "sim_dom"], alternative="two-sided").pvalue)
    abeta_gt5_dadj_p = float(mannwhitneyu(valid.loc[m5_val, "sim_dadj"], valid.loc[m0_val, "sim_dadj"], alternative="two-sided").pvalue)
    abeta_gt5_dadj_z_p = float(mannwhitneyu(valid.loc[m5_val, "sim_dadj_z"].dropna(), valid.loc[m0_val, "sim_dadj_z"].dropna(), alternative="two-sided").pvalue)

    # Proper correlations vs raw non-demeaned zero-inflated PAbeta/PpTau
    r_ab_dom, p_ab_dom = spearmanr(valid["sim_dom"], valid["PAbeta"])
    r_ab_dadj, p_ab_dadj = spearmanr(valid["sim_dadj"], valid["PAbeta"])
    r_ab_fadj, p_ab_fadj = spearmanr(valid["sim_fadj"], valid["PAbeta"])
    r_tau_dom, p_tau_dom = spearmanr(valid["sim_dom"], valid["PpTau"])
    r_tau_dadj, p_tau_dadj = spearmanr(valid["sim_dadj"], valid["PpTau"])
    r_tau_fadj, p_tau_fadj = spearmanr(valid["sim_fadj"], valid["PpTau"])
    r_fad_ab, p_fad_ab = spearmanr(valid["frac_dom"], valid["PAbeta"])
    r_fad_tau, p_fad_tau = spearmanr(valid["frac_dom"], valid["PpTau"])
    r_pig_dom, p_pig_dom = spearmanr(valid["sim_dom"], valid["pig_dom"])
    r_depth, _ = spearmanr(df["sim_h"], df["sum_gene"])

    sl_ab_dom, sl_ab_dadj, sl_names = [], [], []
    for sid, sg in valid.groupby("sample_id"):
        sl_names.append(str(sid))
        sl_ab_dom.append(spearmanr(sg["sim_dom"], sg["PAbeta"])[0])
        sl_ab_dadj.append(spearmanr(sg["sim_dadj"], sg["PAbeta"])[0])
    _, p_wil_ab = wilcoxon(sl_ab_dom, alternative="less")
    _, p_wil_abd = wilcoxon(sl_ab_dadj, alternative="less")

    pg_stats = {}
    ref_n = valid[valid["path_groups"] == "none"]
    for pg_name, pg_vals in [
        ("none", ["none"]),
        ("n_Ab", ["n_Ab"]),
        ("Ab", ["Ab"]),
        ("both", ["both"]),
        ("Ab_or_both", ["Ab", "both"]),
        ("pTau", ["pTau"]),
    ]:
        sub = valid[valid["path_groups"].isin(pg_vals)]
        _, pm_dom = mannwhitneyu(sub["sim_dom"], ref_n["sim_dom"], alternative="two-sided") if pg_name != "none" else (0, 1.0)
        _, pm_dadj = mannwhitneyu(sub["sim_dadj"], ref_n["sim_dadj"], alternative="two-sided") if pg_name != "none" else (0, 1.0)
        _, pm_fadj = mannwhitneyu(sub["sim_fadj"], ref_n["sim_fadj"], alternative="two-sided") if pg_name != "none" else (0, 1.0)
        pg_stats[pg_name] = {
            "n": int(len(sub)),
            "sim_dom_mean": round(float(sub["sim_dom"].mean()), 5),
            "sim_dom_p": float(pm_dom),
            "sim_dadj_mean": round(float(sub["sim_dadj"].mean()), 5),
            "sim_dadj_p": float(pm_dadj),
            "sim_fadj_mean": round(float(sub["sim_fadj"].mean()), 5),
            "sim_fadj_p": float(pm_fadj),
            "fracAD_dom_mean": round(float(sub["frac_dom"].mean()), 5),
        }

    slide_pairs = []
    for sl_id, sg in df[~df["is_WM"]].groupby("slide"):
        c_m = sg[sg["diagnosis"] == "Control"]["sim_h"].mean()
        for sid, ags in sg[sg["diagnosis"] == "AD"].groupby("sample_id"):
            slide_pairs.append({
                "slide": str(sl_id),
                "ad_slice": str(sid),
                "braak": str(ags["braak"].iloc[0]),
                "ctrl_mean": round(float(c_m), 5),
                "ad_mean": round(float(ags["sim_h"].mean()), 5),
                "ad_lt_ctrl": bool(ags["sim_h"].mean() < c_m),
            })
    n_ad_lt = sum(x["ad_lt_ctrl"] for x in slide_pairs)
    ws_str = f"{n_ad_lt}/{len(slide_pairs)}"

    summary[m] = {
        "gm_gt_wm_10": int(gm_gt),
        "depth_rho_nGenes": round(float(r_depth), 4),
        "sim_vs_PIG_dom_rho": round(float(r_pig_dom), 4),
        "sim_vs_PIG_dom_p": float(p_pig_dom),
        "pooled_sim_dom_vs_PAbeta": {"rho": round(float(r_ab_dom), 4), "p": float(p_ab_dom)},
        "pooled_sim_dadj_vs_PAbeta": {"rho": round(float(r_ab_dadj), 4), "p": float(p_ab_dadj)},
        "pooled_sim_fadj_vs_PAbeta": {"rho": round(float(r_ab_fadj), 4), "p": float(p_ab_fadj)},
        "perslice_PAbeta_dom": {
            "slices": sl_names,
            "rhos": [round(float(x), 4) for x in sl_ab_dom],
            "neg_of_7": int((np.array(sl_ab_dom) < 0).sum()),
            "med": round(float(np.median(sl_ab_dom)), 4),
            "wilcoxon_p_less": float(p_wil_ab),
        },
        "perslice_PAbeta_dadj": {
            "slices": sl_names,
            "rhos": [round(float(x), 4) for x in sl_ab_dadj],
            "neg_of_7": int((np.array(sl_ab_dadj) < 0).sum()),
            "med": round(float(np.median(sl_ab_dadj)), 4),
            "wilcoxon_p_less": float(p_wil_abd),
        },
        "pooled_sim_dom_vs_PpTau": {"rho": round(float(r_tau_dom), 4), "p": float(p_tau_dom)},
        "pooled_sim_dadj_vs_PpTau": {"rho": round(float(r_tau_dadj), 4), "p": float(p_tau_dadj)},
        "pooled_sim_fadj_vs_PpTau": {"rho": round(float(r_tau_fadj), 4), "p": float(p_tau_fadj)},
        "fracAD_dom_vs_PAbeta": {"rho": round(float(r_fad_ab), 4), "p": float(p_fad_ab)},
        "fracAD_dom_vs_PpTau": {"rho": round(float(r_fad_tau), 4), "p": float(p_fad_tau)},
        "path_groups": pg_stats,
        "within_slide_ad_lt_ctrl": ws_str,
        "slide_pairs": slide_pairs,
        "abeta_gt5_vs_0_z_mwu_p": abeta_gt5_z_p,
        "abeta_gt5_vs_0_dom_mwu_p": abeta_gt5_dom_p,
        "abeta_gt5_vs_0_dadj_mwu_p": abeta_gt5_dadj_p,
        "abeta_gt5_vs_0_dadj_z_mwu_p": abeta_gt5_dadj_z_p,
    }
    print(f"\n*** {m.upper()} (GM>WM {gm_gt}/10 | depth rho={r_depth:+.3f} | within-slide AD<Ctrl {ws_str}) ***")
    print(f"  sim_dom vs PIG    : rho={r_pig_dom:+.4f} (P={p_pig_dom:.2e})")
    print(f"  sim vs PAbeta     : dom rho={r_ab_dom:+.4f} ({p_ab_dom:.2e}) | depth-adj rho={r_ab_dadj:+.4f} ({p_ab_dadj:.2e}) | 6CT+depth+DAPI rho={r_ab_fadj:+.4f} ({p_ab_fadj:.2e})")
    print(f"  per-slice PAbeta  : dom neg={(np.array(sl_ab_dom)<0).sum()}/7 med={np.median(sl_ab_dom):+.4f} (Wilcoxon P={p_wil_ab:.4g}) | depth-adj neg={(np.array(sl_ab_dadj)<0).sum()}/7 med={np.median(sl_ab_dadj):+.4f} (P={p_wil_abd:.4g})")
    print(f"  sim vs PpTau      : dom rho={r_tau_dom:+.4f} ({p_tau_dom:.2e}) | depth-adj rho={r_tau_dadj:+.4f} ({p_tau_dadj:.2e}) | 6CT+depth+DAPI rho={r_tau_fadj:+.4f} ({p_tau_fadj:.2e})")
    print(f"  fracAD vs IF      : PAbeta rho={r_fad_ab:+.4f} ({p_fad_ab:.2e}) | PpTau rho={r_fad_tau:+.4f} ({p_fad_tau:.2e})")
    for pg in ["none", "n_Ab", "Ab", "both", "Ab_or_both", "pTau"]:
        ps = pg_stats[pg]
        n_pg = ps["n"]
        print(f"    {pg:10s} (n={n_pg:4d}): dom={ps['sim_dom_mean']:+.5f} (P={ps['sim_dom_p']:.2e}) | dadj={ps['sim_dadj_mean']:+.5f} (P={ps['sim_dadj_p']:.2e}) | fadj={ps['sim_fadj_mean']:+.5f} (P={ps['sim_fadj_p']:.2e}) | fracAD_dom={ps['fracAD_dom_mean']:+.4f}")

out_csv = os.path.join(SPG_DIR, "spg_all4_spots.csv.gz")
out_json = os.path.join(SPG_DIR, "spg_all4_summary.json")
export_df.to_csv(out_csv, index=False, compression="gzip")
with open(out_json, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\nEXPORTED {out_csv} & {out_json}")
