#!/usr/bin/env python
"""
Unified Multi-Model Public AD Spatial Validation Evaluator (Reviewer #3 Comment #2):
Evaluates SCimilarity, CellPLM, scGPT, and Geneformer-12L-30M identically across:
  - All 125 Visium sections (352,993 spots):
      1. Human MTG (GSE220442; 6 slices: 3 Ctrl vs 3 AD, 25,293 spots)
      2. Human PFC (GSE233208; 39 slices / 39 donors via curated Miyoshi Table S1: 10 Ctrl, 9 earlyAD, 10 AD, 10 AD-DS, 115,451 spots)
      3. Mouse 5xFAD longitudinal (GSE233208; 80 slices: 4/6/8/12 mo WT vs 5X, 212,249 spots)
All queried against the EXACT SAME 1,035,180-cell Focused AD Atlas (429,588 healthy NO reference cells).
"""
import os
import json
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu, t as tdist

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
AD_VAL_ROOT = os.environ.get("SCRET_AD_RESULTS_DIR", os.path.join(RESULTS_ROOT, "ad_validation"))
BASE_RES = os.environ.get("SCRET_AD_BASE_RES_DIR", os.path.join(AD_VAL_ROOT, "results"))
EMB_DIR  = os.environ.get("SCRET_AD_EMB_DIR", os.path.join(AD_VAL_ROOT, "multimodel_embs"))
OUT_DIR  = os.environ.get("SCRET_AD_MM_OUT_DIR", os.path.join(AD_VAL_ROOT, "multimodel_results"))
os.makedirs(OUT_DIR, exist_ok=True)

MTG_GM = {"Layer 1", "Layer 2", "Layer 3", "Layer 4", "Layer 5", "Layer 6"}
MOUSE_CTX_HIP = {
    "ctx-olfactory", "ctx-upper-layers", "ctx-deep-layers",
    "hippocampus", "hippocampus-pyramidal",
}
DECONV_COLS = [
    "ASC_deconv", "EX_deconv", "INH_deconv", "MG_deconv",
    "ODC_deconv", "OPC_deconv", "VASC_deconv",
]


def ols_cluster_se(df, y_col, dx_col, ref_dx, layer_col, umi_col, gene_col, cluster_col):
    sub = df[[y_col, dx_col, layer_col, umi_col, gene_col, cluster_col]].dropna().copy()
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
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    n, k = X.shape
    clusters = sub[cluster_col].astype(str).to_numpy()
    uniq_c = np.unique(clusters)
    G = len(uniq_c)
    meat = np.zeros((k, k), dtype=np.float64)
    for c in uniq_c:
        m = (clusters == c)
        sc_vec = X[m].T @ resid[m]
        meat += np.outer(sc_vec, sc_vec)
    scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    V_cl = scale * (XtX_inv @ meat @ XtX_inv)
    se_cl = np.sqrt(np.maximum(np.diag(V_cl), 1e-18))
    t_cl = beta / se_cl
    p_cl = 2.0 * tdist.sf(np.abs(t_cl), df=max(n - k, 1))
    out = {}
    for nm, b, tc, pc in zip(names, beta, t_cl, p_cl):
        if nm.startswith("dx_"):
            out[nm] = {
                "beta": round(float(b), 6),
                "cluster_t": round(float(tc), 2),
                "cluster_p": float(pc),
                "n_spots": int(n),
                "n_slices": int(G),
            }
    return out


def partial_spearman_resid(df, x_col, y_col, layer_col, cov_cols):
    sub = df[[x_col, y_col, layer_col] + cov_cols].dropna().copy()
    if len(sub) < 20:
        return np.nan, np.nan
    cols = [np.ones(len(sub))]
    layers = sorted(sub[layer_col].astype(str).unique())[1:]
    for l in layers:
        cols.append((sub[layer_col].astype(str) == l).to_numpy(dtype=np.float64))
    for c in cov_cols:
        v = sub[c].to_numpy(dtype=np.float64)
        if "Count" in c or "Feature" in c:
            v = np.log1p(np.maximum(v, 0.0))
        cols.append(v)
    X = np.column_stack(cols)
    bx, _, _, _ = np.linalg.lstsq(X, sub[x_col].to_numpy(dtype=np.float64), rcond=None)
    by, _, _, _ = np.linalg.lstsq(X, sub[y_col].to_numpy(dtype=np.float64), rcond=None)
    rx = sub[x_col].to_numpy(dtype=np.float64) - X @ bx
    ry = sub[y_col].to_numpy(dtype=np.float64) - X @ by
    r, p = spearmanr(rx, ry)
    return float(r), float(p)


def eval_one_model(model_name, df1_base, df2_base, df3_base, scores_npz=None):
    df1 = df1_base.copy()
    df2 = df2_base.copy()
    df3 = df3_base.copy()
    if scores_npz is not None:
        z = np.load(scores_npz)
        for df, ds in [(df1, "mtg"), (df2, "pfc"), (df3, "5xfad")]:
            assert len(df) == len(z[f"{ds}_sim_healthy_top50"]), f"{model_name} {ds} length mismatch"
            df["sim_healthy_top50"] = z[f"{ds}_sim_healthy_top50"].astype(np.float64)
            df["sim_all_top50"] = z[f"{ds}_sim_all_top50"].astype(np.float64)
            df["frac_AD_top50"] = z[f"{ds}_frac_AD_top50"].astype(np.float64)

    res = {"model": model_name}

    # --- 1. Human GM > WM Baseline (all 45 slices: 6 MTG + 39 PFC) ---
    mtg_gmwm_rows = []
    for sid, g in df1.groupby("slice_id"):
        gm_v = g[g["Layer"].isin(MTG_GM)]["sim_healthy_top50"].mean()
        wm_v = g[g["Layer"] == "White Matter"]["sim_healthy_top50"].mean()
        mtg_gmwm_rows.append({
            "model": model_name, "cohort": "MTG", "slice": str(sid),
            "group": str(g["category"].iloc[0]), "gm": float(gm_v), "wm": float(wm_v),
            "gm_gt_wm": bool(gm_v > wm_v),
        })
    pfc_gmwm_rows = []
    for sid, g in df2.groupby("Sample"):
        is_wm = g["annotation"].astype(str).str.startswith("WM")
        gm_v = g[~is_wm]["sim_healthy_top50"].mean()
        wm_v = g[is_wm]["sim_healthy_top50"].mean()
        pfc_gmwm_rows.append({
            "model": model_name, "cohort": "PFC", "slice": str(sid),
            "group": str(g["Diagnosis"].iloc[0]), "gm": float(gm_v), "wm": float(wm_v),
            "gm_gt_wm": bool(gm_v > wm_v),
        })
    gmwm_df = pd.DataFrame(mtg_gmwm_rows + pfc_gmwm_rows)
    res["mtg_gm_gt_wm"] = int(sum(r["gm_gt_wm"] for r in mtg_gmwm_rows))
    res["pfc_gm_gt_wm"] = int(sum(r["gm_gt_wm"] for r in pfc_gmwm_rows))
    res["human_45_gm_gt_wm"] = res["mtg_gm_gt_wm"] + res["pfc_gm_gt_wm"]
    res["mtg_gm_mean"] = round(float(np.mean([r["gm"] for r in mtg_gmwm_rows])), 5)
    res["mtg_wm_mean"] = round(float(np.mean([r["wm"] for r in mtg_gmwm_rows])), 5)
    res["pfc_gm_mean"] = round(float(np.mean([r["gm"] for r in pfc_gmwm_rows])), 5)
    res["pfc_wm_mean"] = round(float(np.mean([r["wm"] for r in pfc_gmwm_rows])), 5)

    # --- 2. 5xFAD Longitudinal Shift (80 slices: 4/6/8/12 mo) ---
    mouse_reg_rows = []
    for age in ["4mo", "6mo", "8mo", "12mo"]:
        sub_a = df3[df3["Age"].astype(str) == age]
        for reg in ["WM1", "hippocampus-pyramidal", "thalamus2", "ctx-deep-layers", "thalamus1", "ctx-upper-layers"]:
            sr = sub_a[sub_a["annotation"].astype(str) == reg]
            v5 = sr[sr["Condition"] == "5X"]["sim_healthy_top50"]
            vw = sr[sr["Condition"] == "WT"]["sim_healthy_top50"]
            d_eff = (v5.mean() - vw.mean()) / np.sqrt(0.5 * (v5.var() + vw.var()) + 1e-12)
            s5 = sr[sr["Condition"] == "5X"].groupby("SAMPLE")["sim_healthy_top50"].mean()
            sw = sr[sr["Condition"] == "WT"].groupby("SAMPLE")["sim_healthy_top50"].mean()
            _, p_sl = mannwhitneyu(s5, sw, alternative="two-sided")
            mouse_reg_rows.append({
                "model": model_name, "age": age, "region": reg,
                "cohens_d": round(float(d_eff), 4), "slice_mwu_p": float(p_sl),
            })
        sub_gm = sub_a[~sub_a["annotation"].astype(str).str.startswith("WM")]
        res[f"5xFAD_{age}_GM_ols"] = ols_cluster_se(
            sub_gm, "sim_healthy_top50", "Condition", "WT", "annotation",
            "nCount_Spatial", "nFeature_Spatial", "SAMPLE",
        )
        res[f"5xFAD_{age}_GM_fracAD_ols"] = ols_cluster_se(
            sub_gm, "frac_AD_top50", "Condition", "WT", "annotation",
            "nCount_Spatial", "nFeature_Spatial", "SAMPLE",
        )

    # --- 3. Pooled & Per-Slice Within-Layer Pathology Correlations (All 125 slices) ---
    pooled_rows = []
    perslice_rows = []

    def add_within_layer(sub, cohort, group, age, slice_col, layer_col, metrics):
        for met in metrics:
            valid = sub[["sim_healthy_top50", met, slice_col, layer_col]].dropna().copy()
            r_sim = valid["sim_healthy_top50"] - valid.groupby([slice_col, layer_col])["sim_healthy_top50"].transform("mean")
            r_met = valid[met] - valid.groupby([slice_col, layer_col])[met].transform("mean")
            rho, p = spearmanr(r_sim, r_met)
            pooled_rows.append({
                "model": model_name, "cohort": cohort, "group": group, "age": age,
                "metric": met, "n_spots": int(len(valid)),
                "within_layer_rho": round(float(rho), 4), "p": float(p),
            })
            if met in ("mod_PIG_plaque", "mod_DAM_microglia", "mod_Reactive_Astro", "EX_deconv"):
                for sid, sg in valid.groupby(slice_col):
                    rs = sg["sim_healthy_top50"] - sg.groupby(layer_col)["sim_healthy_top50"].transform("mean")
                    rm = sg[met] - sg.groupby(layer_col)[met].transform("mean")
                    r_s, p_s = spearmanr(rs, rm)
                    perslice_rows.append({
                        "model": model_name, "cohort": cohort, "group": group, "age": age,
                        "slice": str(sid), "metric": met, "n_spots": int(len(sg)),
                        "rho": float(r_s), "p": float(p_s),
                    })

    df1_gm = df1[df1["Layer"].isin(MTG_GM)]
    for grp in ["control", "AD"]:
        add_within_layer(
            df1_gm[df1_gm["category"] == grp], "MTG", grp, "NA", "slice_id", "Layer",
            ["mod_PIG_plaque", "mod_DAM_microglia", "mod_Reactive_Astro"],
        )

    df2_gm = df2[~df2["annotation"].astype(str).str.startswith("WM")]
    for grp in ["Control", "earlyAD", "AD", "AD_DS"]:
        add_within_layer(
            df2_gm[df2_gm["Diagnosis"] == grp], "PFC", grp, "NA", "Sample", "annotation",
            ["mod_PIG_plaque", "mod_DAM_microglia", "mod_Reactive_Astro", "EX_deconv", "ASC_deconv", "MG_deconv"],
        )

    df3_ch = df3[df3["annotation"].isin(MOUSE_CTX_HIP)]
    df3_gm = df3[~df3["annotation"].astype(str).str.startswith("WM")]
    for age in ["4mo", "6mo", "8mo", "12mo"]:
        for grp in ["WT", "5X"]:
            # Pooled correlations on cortex + hippocampus (matches within_layer_pathology_correlations.csv / Fig R6d)
            sub_ch = df3_ch[(df3_ch["Age"] == age) & (df3_ch["Condition"] == grp)]
            for met in ["mod_PIG_plaque", "mod_DAM_microglia", "mod_Reactive_Astro"]:
                valid = sub_ch[["sim_healthy_top50", met, "SAMPLE", "annotation"]].dropna().copy()
                r_sim = valid["sim_healthy_top50"] - valid.groupby(["SAMPLE", "annotation"])["sim_healthy_top50"].transform("mean")
                r_met = valid[met] - valid.groupby(["SAMPLE", "annotation"])[met].transform("mean")
                rho, p = spearmanr(r_sim, r_met)
                pooled_rows.append({
                    "model": model_name, "cohort": "5xFAD", "group": grp, "age": age,
                    "metric": met, "n_spots": int(len(valid)),
                    "within_layer_rho": round(float(rho), 4), "p": float(p),
                })
            # Per-slice correlations on cortex + hippocampus (matches multimodel_perslice_within_layer_rho.csv / Table R9 / Fig R11)
            for met in ["mod_PIG_plaque", "mod_DAM_microglia", "mod_Reactive_Astro"]:
                valid = sub_ch[["sim_healthy_top50", met, "SAMPLE", "annotation"]].dropna().copy()
                for sid, sg in valid.groupby("SAMPLE"):
                    rs = sg["sim_healthy_top50"] - sg.groupby("annotation")["sim_healthy_top50"].transform("mean")
                    rm = sg[met] - sg.groupby("annotation")[met].transform("mean")
                    r_s, p_s = spearmanr(rs, rm)
                    perslice_rows.append({
                        "model": model_name, "cohort": "5xFAD", "group": grp, "age": age,
                        "slice": str(sid), "metric": met, "n_spots": int(len(sg)),
                        "rho": float(r_s), "p": float(p_s),
                    })

    ps_df = pd.DataFrame(perslice_rows)
    for met in ["mod_PIG_plaque", "mod_DAM_microglia", "mod_Reactive_Astro"]:
        sub_m = ps_df[ps_df["metric"] == met]
        for age in ["4mo", "6mo", "8mo", "12mo"]:
            a5 = sub_m[(sub_m["cohort"] == "5xFAD") & (sub_m["age"] == age) & (sub_m["group"] == "5X")]["rho"].values
            aw = sub_m[(sub_m["cohort"] == "5xFAD") & (sub_m["age"] == age) & (sub_m["group"] == "WT")]["rho"].values
            _, p_mwu = mannwhitneyu(a5, aw, alternative="two-sided")
            res[f"5xFAD_{age}_slice_{met}"] = {
                "med_WT": round(float(np.median(aw)), 4),
                "med_5X": round(float(np.median(a5)), 4),
                "mwu_p": float(p_mwu),
            }
        ma = sub_m[(sub_m["cohort"] == "MTG") & (sub_m["group"] == "AD")]["rho"].values
        mc = sub_m[(sub_m["cohort"] == "MTG") & (sub_m["group"] == "control")]["rho"].values
        res[f"MTG_slice_{met}"] = {
            "med_Ctrl": round(float(np.median(mc)), 4),
            "med_AD": round(float(np.median(ma)), 4),
        }
        res[f"all125_neg_{met}"] = int((sub_m["rho"] < 0).sum())

    # --- 4. PFC 7-CT Deconvolution + UMI/nGene + Slice+Layer Partial Correlation ---
    pfc_adds = df2_gm[df2_gm["Diagnosis"] == "AD_DS"].copy()
    pfc_adds["slice_layer"] = pfc_adds["Sample"].astype(str) + "__" + pfc_adds["annotation"].astype(str)
    r_7ct, p_7ct = partial_spearman_resid(
        pfc_adds, "sim_healthy_top50", "mod_PIG_plaque", "slice_layer",
        DECONV_COLS + ["nCount_Spatial", "nFeature_Spatial"],
    )
    res["PFC_ADDS_PIG_7ct_depth_partial"] = {"rho": round(r_7ct, 4), "p": p_7ct}
    pfc_depth_neg = 0
    pfc_depth_rhos = []
    for sid, sg in df2_gm.groupby("Sample"):
        rs, _ = partial_spearman_resid(
            sg, "sim_healthy_top50", "mod_PIG_plaque", "annotation",
            ["nCount_Spatial", "nFeature_Spatial"],
        )
        pfc_depth_rhos.append(rs)
        if rs < 0:
            pfc_depth_neg += 1
    res["PFC_39_depth_adj_PIG_neg"] = int(pfc_depth_neg)
    res["PFC_39_depth_adj_PIG_median"] = round(float(np.nanmedian(pfc_depth_rhos)), 4)

    return res, gmwm_df, pd.DataFrame(mouse_reg_rows), pd.DataFrame(pooled_rows), ps_df


def main():
    print("Loading base spot_results CSVs...", flush=True)
    df1 = pd.read_csv(f"{BASE_RES}/GSE220442_spot_results.csv.gz", low_memory=False)
    df2 = pd.read_csv(f"{BASE_RES}/GSE233208_human_pfc_spot_results.csv.gz", low_memory=False)
    # Apply curated 39-donor Miyoshi Table S1 staging when available
    table_s1_candidates = [
        os.path.join(BASE_RES, "miyoshi_table_s1.csv"),
        os.path.join(REPO_ROOT, "results", "source_data", "r2_summaries", "miyoshi_table_s1.csv"),
    ]
    for s1_path in table_s1_candidates:
        if os.path.exists(s1_path):
            meta_s1 = pd.read_csv(s1_path)
            dx_map = dict(zip(meta_s1["Seq.ID"].astype(str), meta_s1["Diagnosis"].astype(str)))
            mapped_dx = df2["Sample"].astype(str).map(dx_map)
            if mapped_dx.notna().all():
                df2["Diagnosis"] = mapped_dx
            break
    df3 = pd.read_csv(f"{BASE_RES}/GSE233208_5xfad_spot_results.csv.gz", low_memory=False)

    models = [("SCimilarity", None)]
    for m_label, fname in [
        ("CellPLM", f"{EMB_DIR}/cellplm_retrieval_scores.npz"),
        ("scGPT", f"{EMB_DIR}/scgpt_retrieval_scores.npz"),
        ("Geneformer", f"{EMB_DIR}/geneformer_retrieval_scores.npz"),
    ]:
        if os.path.exists(fname):
            models.append((m_label, fname))

    all_summaries = {}
    gmwm_all, mreg_all, pooled_all, ps_all = [], [], [], []
    for m_label, npz_p in models:
        print(f"\n=== Evaluating {m_label} ===", flush=True)
        res, gdf, mrdf, pdf, psdf = eval_one_model(m_label, df1, df2, df3, npz_p)
        all_summaries[m_label] = res
        gmwm_all.append(gdf)
        mreg_all.append(mrdf)
        pooled_all.append(pdf)
        ps_all.append(psdf)
        print(f"  Human GM>WM: {res['human_45_gm_gt_wm']}/45 (MTG {res['mtg_gm_gt_wm']}/6, PFC {res['pfc_gm_gt_wm']}/39)")
        ols12 = res["5xFAD_12mo_GM_ols"]["dx_5X"]
        print(f"  5xFAD 12mo GM OLS: beta={ols12['beta']:+.5f}, cluster_t={ols12['cluster_t']:+.2f}, P={ols12['cluster_p']:.4g}")
        p12 = res["5xFAD_12mo_slice_mod_PIG_plaque"]
        d12 = res["5xFAD_12mo_slice_mod_DAM_microglia"]
        print(f"  5xFAD 12mo slice PIG: WT={p12['med_WT']:+.3f} vs 5X={p12['med_5X']:+.3f} (MWU P={p12['mwu_p']:.4g})")
        print(f"  5xFAD 12mo slice DAM: WT={d12['med_WT']:+.3f} vs 5X={d12['med_5X']:+.3f} (MWU P={d12['mwu_p']:.4g})")
        print(f"  MTG slice PIG: Ctrl={res['MTG_slice_mod_PIG_plaque']['med_Ctrl']:+.3f} vs AD={res['MTG_slice_mod_PIG_plaque']['med_AD']:+.3f}")
        print(f"  PFC AD-DS 7-CT+depth partial PIG rho: {res['PFC_ADDS_PIG_7ct_depth_partial']['rho']:+.4f} (P={res['PFC_ADDS_PIG_7ct_depth_partial']['p']:.3g}); depth-adj <0: {res['PFC_39_depth_adj_PIG_neg']}/39")
        print(f"  All 125 slices rho<0: PIG={res['all125_neg_mod_PIG_plaque']}/125, DAM={res['all125_neg_mod_DAM_microglia']}/125")

    with open(f"{OUT_DIR}/multimodel_ad_summary.json", "w") as f:
        json.dump(all_summaries, f, indent=2)
    pd.concat(gmwm_all, ignore_index=True).to_csv(f"{OUT_DIR}/multimodel_gm_wm_45slices.csv", index=False)
    pd.concat(mreg_all, ignore_index=True).to_csv(f"{OUT_DIR}/multimodel_5xfad_region_age.csv", index=False)
    pd.concat(pooled_all, ignore_index=True).to_csv(f"{OUT_DIR}/multimodel_pooled_within_layer_rho.csv", index=False)
    pd.concat(ps_all, ignore_index=True).to_csv(f"{OUT_DIR}/multimodel_perslice_within_layer_rho.csv", index=False)

    # Export 8 representative slices with ALL models' sim_healthy_top50 for multi-model spatial strips!
    rep_specs = [
        ("MTG_T4857", df1, "slice_id", "T4857", "mtg"),
        ("MTG_2-3", df1, "slice_id", "2-3", "mtg"),
        ("MTG_Ctrl_1-1", df1, "slice_id", "1-1", "mtg"),
        ("PFC_AD_DS_Dec13_H4", df2, "Sample", "Dec_13_2021_Human4", "pfc"),
        ("PFC_AD_DS_Nov24_H16", df2, "Sample", "Nov_24_2021_VisiumHuman_16", "pfc"),
        ("Mouse12m_5X_522", df3, "SAMPLE", "522", "5xfad"),
        ("Mouse12m_5X_314", df3, "SAMPLE", "314", "5xfad"),
        ("Mouse12m_WT_513", df3, "SAMPLE", "513", "5xfad"),
    ]
    loaded_npzs = {m: np.load(p) for m, p in models if p is not None}
    os.makedirs(f"{OUT_DIR}/rep_slices", exist_ok=True)
    for tag, dfb, scol, sval, ds_key in rep_specs:
        mask = (dfb[scol].astype(str) == sval).to_numpy()
        keep_cols = [
            c for c in [
                "Unnamed: 0", "imagecol", "imagerow", "Layer", "annotation",
                "mod_PIG_plaque", "mod_DAM_microglia", "mod_Reactive_Astro", "sim_healthy_top50",
            ] if c in dfb.columns
        ]
        sub = dfb.loc[mask, keep_cols].copy().rename(columns={"sim_healthy_top50": "sim_SCimilarity"})
        for m_label, z in loaded_npzs.items():
            sub[f"sim_{m_label}"] = z[f"{ds_key}_sim_healthy_top50"][mask].astype(np.float32)
        sub.to_csv(f"{OUT_DIR}/rep_slices/{tag}.csv.gz", index=False, compression="gzip")
    print(f"\nSaved all multimodel outputs to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
