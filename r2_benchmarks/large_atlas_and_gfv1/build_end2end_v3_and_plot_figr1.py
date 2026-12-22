#!/usr/bin/env python3
"""
Build Master v3 End-to-End Annotation Benchmark CSV (5 Regimes, Exact Manuscript Geneformer-12L-30M V1,
including the Large-Scale 500k-Cell Multi-Organ Human Atlas -> 6 Unseen 2026 Cohorts) AND generate
Nature-grade Response Figure R1 (FigR1_end2end_annotation.{pdf,png}):
  a, End-to-end accuracy across 11 workflows x 5 regimes (uniform 3dp, gold column winners).
  b, Class-balanced macro-F1 across 11 workflows x 5 regimes (uniform 3dp, gold column winners).
  c, 500k Multi-Organ Atlas scaling frontier: official CL-lineage macro-F1 vs offline setup time
     (log scale; marker area = peak GPU VRAM; dashed Pareto frontier).
  d, Arterial-Aorta fine-tuning source-overfitting diagnostic (Geneformer-12L-30M): reference scRNA
     validation accuracy (dashed) vs target Slide-seq query accuracy (solid) across epochs for
     Full-FT (lr=5e-5, 2e-5, 1e-5) and frozen-backbone linear probe vs frozen retrieval (0.688).
"""
import os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "regular",
    "font.size": 8.0,
    "axes.titlesize": 9.4,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.6,
    "axes.labelweight": "normal",
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 8.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#111111",
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESULTS_ROOT = os.environ.get("SCRET_RESULTS_DIR", os.path.join(REPO_ROOT, "results"))
E = os.environ.get("SCRET_END2END_DIR", os.path.join(RESULTS_ROOT, "end2end"))
OUT = os.environ.get("SCRET_FIGURES_DIR", os.path.join(RESULTS_ROOT, "figures"))
os.makedirs(OUT, exist_ok=True)

FAM_PAL = {
    "Established classifier": "#2E7D6F",
    "Fine-tuned FM":          "#B83A2D",
    "Frozen FM retrieval":    "#1F5A8A",
    "Traditional retrieval":  "#C4732A",
}

WF_ORDER = [
    ("CellTypist (default)",       "Established classifier", "celltypist_default"),
    ("CellTypist (maj. vote)",     "Established classifier", "celltypist_mv"),
    ("scANVI (zero-shot)",         "Established classifier", "scanvi_zs"),
    ("scANVI + scArches",          "Established classifier", "scanvi_scarches"),
    ("Geneformer-12L-30M (FT)",    "Fine-tuned FM",          "gf_v1_ft"),
    ("scGPT-human (FT)",           "Fine-tuned FM",          "scgpt_ft"),
    ("SCimilarity (frozen)",       "Frozen FM retrieval",    "scimilarity_frozen"),
    ("scGPT-human (frozen)",       "Frozen FM retrieval",    "scgpt_frozen"),
    ("Geneformer-12L-30M (frozen)","Frozen FM retrieval",    "gf_v1_frozen"),
    ("scVI (FAISS)",               "Traditional retrieval",  "scvi_faiss"),
    ("PCA (FAISS)",                "Traditional retrieval",  "pca_faiss"),
]


def build_master_v3():
    v2 = pd.read_csv(f"{E}/end2end_master_v2_4datasets_mean.csv").set_index("workflow")
    la = pd.read_csv(f"{E}/large_atlas/large_atlas_all11_ontology_summary.csv").set_index("method_key")

    # Load exact Manuscript Geneformer-12L-30M (V1) Core 4 results
    pan_v1 = pd.read_csv(f"{E}/gf_v1_results/pancreas_gf_v1_4splits.csv")
    pb_v1 = {r["method"]: r for r in json.load(open(f"{E}/gf_v1_results/res_pbmc2026.json"))}
    ao_v1 = {r["method"]: r for r in json.load(open(f"{E}/gf_v1_results/res_aorta.json"))}
    cb_v1 = {r["method"]: r for r in json.load(open(f"{E}/gf_v1_results/res_cerebellum.json"))}

    def gf_v1_core4(tag):
        p = pan_v1[pan_v1["method"] == tag]
        pb, ao, cb = pb_v1[tag], ao_v1[tag], cb_v1[tag]
        return {
            "Pancreas_acc": float(p["accuracy"].mean()),
            "Pancreas_f1": float(p["macro_f1"].mean()),
            "PBMC-2026_acc": float(pb["accuracy"]),
            "PBMC-2026_f1": float(pb["macro_f1"]),
            "Cerebellum-dev_acc": float(cb["accuracy"]),
            "Cerebellum-dev_f1": float(cb["macro_f1"]),
            "Arterial-Aorta_acc": float(ao["accuracy"]),
            "Arterial-Aorta_f1": float(ao["macro_f1"]),
            "core4_train_sec": float(np.mean([p["train_sec"].mean(), pb["train_sec"], cb["train_sec"], ao["train_sec"]])),
            "core4_infer_sec": float(np.mean([p["infer_sec"].mean(), pb["infer_sec"], cb["infer_sec"], ao["infer_sec"]])),
            "core4_max_vram_gb": float(max(p["peak_gpu_mb"].max(), pb["peak_gpu_mb"], cb["peak_gpu_mb"], ao["peak_gpu_mb"]) / 1000.0),
        }

    gf_frz_c4 = gf_v1_core4("Geneformer-V1 (frozen)")
    gf_ft_c4  = gf_v1_core4("Geneformer-V1 (FT)")

    # Load exact manuscript precomputed retrieval embeddings (Pancreas, Cerebellum-dev, Arterial-Aorta)
    # + Major 2 post-fix scVI so every manuscript dataset matches Main Fig. 2 / Round 1 Fig. R4 / Table R4 100%!
    ms_ret = json.load(open(f"{E}/manuscript_exact_retrieval_3ds.json"))

    rows = []
    for wf, cat, mk in WF_ORDER:
        if wf == "Geneformer-12L-30M (frozen)":
            c4 = dict(gf_frz_c4)
        elif wf == "Geneformer-12L-30M (FT)":
            c4 = dict(gf_ft_c4)
        else:
            r2 = v2.loc[wf]
            c4 = {
                "Pancreas_acc": float(r2["Pancreas_acc"]),
                "Pancreas_f1": float(r2["Pancreas_f1"]),
                "PBMC-2026_acc": float(r2["PBMC-2026_acc"]),
                "PBMC-2026_f1": float(r2["PBMC-2026_f1"]),
                "Cerebellum-dev_acc": float(r2["Cerebellum-dev_acc"]),
                "Cerebellum-dev_f1": float(r2["Cerebellum-dev_f1"]),
                "Arterial-Aorta_acc": float(r2["Arterial-Aorta_acc"]),
                "Arterial-Aorta_f1": float(r2["Arterial-Aorta_f1"]),
                "core4_train_sec": float(r2["mean_train_sec"]),
                "core4_infer_sec": float(r2["mean_infer_sec"]),
                "core4_max_vram_gb": float(r2["max_vram_gb"]),
            }
        # Override manuscript datasets for retrieval baselines with exact manuscript / Major-2-fixed embeddings
        for ds_k, col_p in [("Pancreas", "Pancreas"), ("Cerebellum-dev", "Cerebellum-dev"), ("Arterial-Aorta", "Arterial-Aorta")]:
            if wf in ms_ret.get(ds_k, {}):
                c4[f"{col_p}_acc"] = float(ms_ret[ds_k][wf]["accuracy"])
                c4[f"{col_p}_f1"]  = float(ms_ret[ds_k][wf]["macro_f1"])
        rl = la.loc[mk]
        rec = {
            "workflow": wf,
            "workflow_category": cat,
            "method_key": mk,
            **c4,
            "MultiOrgan_lin_acc": float(rl["lineage_acc"]),
            "MultiOrgan_lin_f1": float(rl["lineage_macro_f1"]),
            "MultiOrgan_exact_acc": float(rl["exact_acc"]),
            "MultiOrgan_exact_f1": float(rl["exact_macro_f1"]),
            "MultiOrgan_isA_acc": float(rl["is_a_acc"]),
            "MultiOrgan_train_sec": float(rl["train_sec"]),
            "MultiOrgan_infer_sec": float(rl["infer_sec"]),
            "MultiOrgan_vram_gb": float(rl["peak_gpu_mb"] / 1000.0),
        }
        rec["mean5_acc"] = float(np.mean([
            rec["Pancreas_acc"], rec["PBMC-2026_acc"], rec["Cerebellum-dev_acc"],
            rec["Arterial-Aorta_acc"], rec["MultiOrgan_lin_acc"]
        ]))
        rec["mean5_f1"] = float(np.mean([
            rec["Pancreas_f1"], rec["PBMC-2026_f1"], rec["Cerebellum-dev_f1"],
            rec["Arterial-Aorta_f1"], rec["MultiOrgan_lin_f1"]
        ]))
        rec["mean4_acc"] = float(np.mean([
            rec["Pancreas_acc"], rec["PBMC-2026_acc"], rec["Cerebellum-dev_acc"], rec["Arterial-Aorta_acc"]
        ]))
        rec["mean4_f1"] = float(np.mean([
            rec["Pancreas_f1"], rec["PBMC-2026_f1"], rec["Cerebellum-dev_f1"], rec["Arterial-Aorta_f1"]
        ]))
        rec["max_vram_all5_gb"] = max(rec["core4_max_vram_gb"], rec["MultiOrgan_vram_gb"])
        rows.append(rec)

    df = pd.DataFrame(rows)
    out_csv = f"{E}/end2end_master_v3_5regimes.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv}\n")
    cols_show = [
        "workflow", "Pancreas_acc", "Pancreas_f1", "PBMC-2026_acc", "PBMC-2026_f1",
        "Cerebellum-dev_acc", "Cerebellum-dev_f1", "Arterial-Aorta_acc", "Arterial-Aorta_f1",
        "MultiOrgan_lin_acc", "MultiOrgan_lin_f1", "MultiOrgan_exact_f1", "mean5_acc", "mean5_f1"
    ]
    print(df[cols_show].round(3).to_string(index=False))
    print("\n=== COMPUTE COST (CORE-4 MEAN vs 500K MULTI-ORGAN ATLAS) ===")
    print(df[["workflow", "core4_train_sec", "core4_infer_sec", "MultiOrgan_train_sec", "MultiOrgan_infer_sec", "MultiOrgan_vram_gb", "max_vram_all5_gb"]].round(2).to_string(index=False))
    return df


def plot_figr1(df):
    la = pd.read_csv(f"{E}/large_atlas/large_atlas_all11_ontology_summary.csv").set_index("method_key")
    abl = pd.read_csv(f"{E}/gf_v1_results/aorta_gf_v1_lr_epoch_ablation.csv")
    gf_frz_aorta = float(df.loc[df["workflow"] == "Geneformer-12L-30M (frozen)", "Arterial-Aorta_acc"].iloc[0])

    # True-Print 1x Canvas: 7.50 x 7.75 in @ 400 DPI
    # Inserts at width=1.0\linewidth (7.0 in x 7.23 in) in US Letter PDF -> ~93.3% native print scale, ZERO float warnings!
    fig = plt.figure(figsize=(7.50, 7.75), dpi=400, facecolor="white")

    # =========================================================================
    # Row 1 — Panels a & b: Uniform 3dp Heatmaps across ALL 5 Regimes
    # Panel letters + titles sit cleanly at the top (matching Panels c, d, e),
    # and the shared workflow-family key sits snugly directly above the heatmaps.
    # =========================================================================
    ax_a = fig.add_axes([0.232, 0.672, 0.318, 0.252])
    ax_b = fig.add_axes([0.592, 0.672, 0.318, 0.252])
    cax  = fig.add_axes([0.924, 0.672, 0.014, 0.252])

    fam_handles = [Patch(facecolor=FAM_PAL[k], edgecolor="none", label=k) for k in FAM_PAL]
    fig.legend(handles=fam_handles, loc="center", bbox_to_anchor=(0.570, 0.946),
               ncol=4, frameon=False, fontsize=7.9, handlelength=1.05, handletextpad=0.35, columnspacing=0.95)

    acc_cols = ["Pancreas_acc", "PBMC-2026_acc", "Cerebellum-dev_acc", "Arterial-Aorta_acc", "MultiOrgan_lin_acc"]
    f1_cols  = ["Pancreas_f1",  "PBMC-2026_f1",  "Cerebellum-dev_f1",  "Arterial-Aorta_f1",  "MultiOrgan_lin_f1"]
    x_labels = [
        "Pancreas\n(LOPO)",
        "PBMC-26\n(26→Ding)",
        "Cereb.\n(m→h)",
        "Aorta\n(ST→sc)",
        "Atlas 500k\n(6×26→TS)",
    ]
    short_y = {
        "CellTypist (default)": "CellTypist (default)",
        "CellTypist (maj. vote)": "CellTypist (maj. vote)",
        "scANVI (zero-shot)": "scANVI (zero-shot)",
        "scANVI + scArches": "scANVI + scArches",
        "Geneformer-12L-30M (FT)": "Geneformer-V1 (FT)",
        "scGPT-human (FT)": "scGPT-human (FT)",
        "SCimilarity (frozen)": "SCimilarity (frozen)",
        "scGPT-human (frozen)": "scGPT-human (frozen)",
        "Geneformer-12L-30M (frozen)": "Geneformer-V1 (frozen)",
        "scVI (FAISS)": "scVI (FAISS Top-50)",
        "PCA (FAISS)": "PCA (FAISS Top-50)",
    }

    acc_mat = df[acc_cols].to_numpy()
    f1_mat  = df[f1_cols].to_numpy()

    for ax_h, mat, show_y in [
        (ax_a, acc_mat, True),
        (ax_b, f1_mat,  False),
    ]:
        im = ax_h.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax_h.set_xticks(np.arange(len(x_labels)))
        ax_h.set_xticklabels(x_labels, fontsize=6.9, color="#111111")
        ax_h.set_yticks(np.arange(len(df)))
        if show_y:
            ax_h.set_yticklabels([short_y[w] for w in df["workflow"]], fontsize=7.8, color="#111111")
            ax_h.tick_params(axis="y", pad=11.0, length=2.5)
            for ri, fam in enumerate(df["workflow_category"]):
                ax_h.add_patch(Rectangle(
                    (-0.80, ri - 0.34), 0.17, 0.68,
                    facecolor=FAM_PAL[fam], edgecolor="none", clip_on=False, zorder=5
                ))
        else:
            ax_h.set_yticklabels([])
            ax_h.tick_params(axis="y", length=0)

        for sp in ax_h.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.55); sp.set_edgecolor("#CCCCCC")

        ax_h.axvline(3.5, color="#FFFFFF", lw=1.4, zorder=4)

        col_max = mat.max(axis=0)
        for r_i in range(mat.shape[0]):
            for c_i in range(mat.shape[1]):
                val = mat[r_i, c_i]
                txt_col = "white" if val >= 0.56 else "#111111"
                ax_h.text(c_i, r_i, f"{val:.3f}", ha="center", va="center", fontsize=7.1, color=txt_col)
                if abs(val - col_max[c_i]) < 5e-4:
                    ax_h.add_patch(Rectangle(
                        (c_i - 0.48, r_i - 0.47), 0.96, 0.94,
                        fill=False, edgecolor="#E69F00", linewidth=1.6, zorder=6
                    ))

    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_linewidth(0.55)
    cb.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cb.ax.tick_params(labelsize=7.5, length=2.4, width=0.6)
    cb.set_label("Score", fontsize=8.4, labelpad=3.5)

    # =========================================================================
    # Row 2 — Panel c (Full Width): Per-Organ Generalization across 6 Unseen 2026 Cohorts
    # =========================================================================
    ax_c = fig.add_axes([0.088, 0.376, 0.892, 0.186])

    organs = [
        ("Blood (Multiome)_lin_f1", "Blood\n(Multiome snRNA)"),
        ("Adipose_lin_f1",          "Adipose\n(snRNA-seq)"),
        ("Small Intestine_lin_f1",  "Small Intestine\n(pediatric IBD)"),
        ("Kidney_lin_f1",           "Kidney\n(10x scRNA)"),
        ("Liver_lin_f1",            "Liver\n(10x scRNA)"),
        ("Lung_lin_f1",             "Lung\n(10x scRNA)"),
    ]
    bar_models = [
        ("scimilarity_frozen", "SCimilarity (frozen)", "#1F5A8A"),
        ("scgpt_frozen",       "scGPT-human (frozen)", "#5B95C2"),
        ("scanvi_scarches",    "scANVI + scArches",    "#2E7D6F"),
        ("scgpt_ft",           "scGPT-human (FT)",     "#B83A2D"),
        ("celltypist_default", "CellTypist (default)", "#A6B0BE"),
    ]

    x_org = np.arange(len(organs))
    n_m = len(bar_models)
    bw = 0.148
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * bw

    org_mat = np.zeros((n_m, len(organs)))
    for mi, (mk, _, _) in enumerate(bar_models):
        for oi, (col_k, _) in enumerate(organs):
            org_mat[mi, oi] = float(la.loc[mk, col_k])

    for mi, (mk, lbl, col) in enumerate(bar_models):
        vals = org_mat[mi]
        bars = ax_c.bar(x_org + offsets[mi], vals, width=bw * 0.90, color=col, edgecolor="none", zorder=3, label=lbl)
        for oi, b in enumerate(bars):
            if mi == int(np.argmax(org_mat[:, oi])):
                v = vals[oi]
                ax_c.text(b.get_x() + b.get_width() / 2.0, v + 0.022, f"{v:.2f}",
                          ha="center", va="bottom", fontsize=7.6, color=col)

    ax_c.axvline(2.5, color="#CBD5E1", ls="--", lw=1.0, zorder=2)
    ax_c.text(1.0, 1.13, "Cross-assay / disease-shift cohorts", ha="center", va="top",
              fontsize=8.4, color="#1F5A8A")
    ax_c.text(4.0, 1.13, "Standard 10x scRNA-seq cohorts", ha="center", va="top",
              fontsize=8.4, color="#2E7D6F")

    ax_c.set_xlim(-0.55, 5.55)
    ax_c.set_ylim(0.0, 1.18)
    ax_c.set_xticks(x_org)
    ax_c.set_xticklabels([o[1] for o in organs], fontsize=7.8, color="#111111")
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_c.tick_params(axis="y", labelsize=7.8)
    ax_c.set_ylabel("CL-lineage macro-F1", fontsize=8.6)
    ax_c.grid(True, axis="y", color="#EFEFEF", lw=0.65, zorder=0)

    c_handles = [Patch(facecolor=col, edgecolor="none", label=lbl) for _, lbl, col in bar_models]
    fig.legend(handles=c_handles, loc="center", bbox_to_anchor=(0.515, 0.580),
               ncol=5, frameon=False, fontsize=7.8, handlelength=1.0, handletextpad=0.30, columnspacing=0.80)

    # =========================================================================
    # Row 3 — Panel d (Bottom-Left): 500k Multi-Organ Atlas Accuracy-Time-VRAM Frontier
    # =========================================================================
    ax_d = fig.add_axes([0.088, 0.062, 0.422, 0.214])
    ax_d.set_xscale("log")

    def vram_to_size(v):
        return 28.0 + 8.5 * np.sqrt(max(v, 0.0) * 10.0)

    pareto_wfs = ["PCA (FAISS)", "SCimilarity (frozen)", "scANVI + scArches", "scGPT-human (FT)"]
    p_df = df.set_index("workflow").loc[pareto_wfs]
    ax_d.plot(p_df["MultiOrgan_train_sec"], p_df["MultiOrgan_lin_f1"],
              color="#888888", ls="--", lw=1.0, alpha=0.85, zorder=2)

    for _, r in df.iterrows():
        col = FAM_PAL[r["workflow_category"]]
        sz = vram_to_size(r["MultiOrgan_vram_gb"])
        ax_d.scatter(r["MultiOrgan_train_sec"], r["MultiOrgan_lin_f1"], s=sz, color=col,
                     edgecolor="white", linewidth=0.65, alpha=0.95, zorder=4)

    t_scim = float(df.loc[df["workflow"] == "SCimilarity (frozen)", "MultiOrgan_train_sec"].iloc[0])
    t_ft   = float(df.loc[df["workflow"] == "scGPT-human (FT)", "MultiOrgan_train_sec"].iloc[0])
    yb = 0.588
    ax_d.plot([t_scim, t_ft], [yb, yb], color="#1F5A8A", lw=0.95, zorder=5)
    ax_d.plot([t_scim, t_scim], [yb - 0.006, yb + 0.006], color="#1F5A8A", lw=0.95, zorder=5)
    ax_d.plot([t_ft, t_ft], [yb - 0.006, yb + 0.006], color="#1F5A8A", lw=0.95, zorder=5)
    ax_d.text(np.sqrt(t_scim * t_ft), yb + 0.004, "35× faster setup (no retraining)",
              ha="center", va="bottom", fontsize=7.6, color="#1F5A8A")

    short_d = {
        "CellTypist (default)": "CellTypist (def.)",
        "CellTypist (maj. vote)": "CellTypist (mv)",
        "scANVI (zero-shot)": "scANVI (zs)",
        "scANVI + scArches": "scANVI+scArches",
        "Geneformer-12L-30M (FT)": "GF-V1 (FT)",
        "scGPT-human (FT)": "scGPT (FT)",
        "SCimilarity (frozen)": "SCimilarity (frz)",
        "scGPT-human (frozen)": "scGPT (frz)",
        "Geneformer-12L-30M (frozen)": "GF-V1 (frz)",
        "scVI (FAISS)": "scVI",
        "PCA (FAISS)": "PCA",
    }
    lbl_off_d = {
        "scGPT-human (FT)":            (-12, -13, "right"),
        "scANVI + scArches":           (  0,  15, "center"),
        "SCimilarity (frozen)":        ( -9,  12, "right"),
        "scANVI (zero-shot)":          ( 11,  -2, "left"),
        "scVI (FAISS)":                (-11,  -5, "right"),
        "scGPT-human (frozen)":        (  0, -17, "center"),
        "Geneformer-12L-30M (FT)":     (-11,  -8, "right"),
        "PCA (FAISS)":                 (  0,  12, "center"),
        "CellTypist (default)":        (  9,   8, "left"),
        "Geneformer-12L-30M (frozen)": (-10,   8, "right"),
        "CellTypist (maj. vote)":      (  9,  -8, "left"),
    }
    for _, r in df.iterrows():
        wf = r["workflow"]
        dx, dy, ha = lbl_off_d[wf]
        ax_d.annotate(
            short_d[wf],
            xy=(r["MultiOrgan_train_sec"], r["MultiOrgan_lin_f1"]),
            xytext=(dx, dy), textcoords="offset points",
            fontsize=7.4, color="#111111", ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.5, shrinkA=1, shrinkB=3.2)
        )

    ax_d.set_xlim(20, 18500)
    ax_d.set_ylim(0.386, 0.620)
    ax_d.set_yticks([0.40, 0.45, 0.50, 0.55, 0.60])
    ax_d.set_xticks([30, 100, 300, 1000, 3000, 10000])
    ax_d.set_xticklabels(["30s", "100s", "5m", "17m", "50m", "2.8h"], fontsize=7.6)
    ax_d.tick_params(axis="y", labelsize=7.6)
    ax_d.set_xlabel("500k atlas offline train / index time (log scale)", fontsize=8.4)
    ax_d.set_ylabel("500k CL-lineage macro-F1", fontsize=8.4)
    ax_d.grid(True, which="major", color="#EFEFEF", lw=0.65, zorder=0)

    vram_ticks = [(0.0, "CPU (0 GB)"), (2.4, "2.4 GB VRAM"), (16.5, "17 GB VRAM")]
    sz_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#888888",
               markeredgecolor="white", markersize=np.sqrt(vram_to_size(v)) * 0.78, label=lbl)
        for v, lbl in vram_ticks
    ]
    ax_d.legend(handles=sz_handles, loc="lower left", bbox_to_anchor=(0.005, 0.005),
                frameon=False, fontsize=7.2, handletextpad=0.25, labelspacing=0.20, borderpad=0.2)

    # =========================================================================
    # Row 3 — Panel e (Bottom-Right): Arterial-Aorta Fine-Tuning Source-Overfitting
    # =========================================================================
    ax_e = fig.add_axes([0.600, 0.062, 0.380, 0.214])

    ax_e.axhline(gf_frz_aorta, color="#1F5A8A", ls="--", lw=1.35, zorder=2)
    ax_e.text(10.1, gf_frz_aorta + 0.025, f"Frozen retrieval ({gf_frz_aorta:.3f})",
              fontsize=7.5, color="#1F5A8A", ha="right", va="bottom")

    cfg_styles = [
        ("Linear-probe (frozen emb_layer=-2)", "Linear probe (frozen)", "#2E7D6F", "o"),
        ("Full-FT lr=5e-5",                    "Full-FT (lr=5e-5)",     "#B83A2D", "s"),
        ("Full-FT lr=2e-5",                    "Full-FT (lr=2e-5)",     "#C4732A", "^"),
        ("Full-FT lr=1e-5",                    "Full-FT (lr=1e-5)",     "#6D28D9", "D"),
    ]
    for cfg_key, lbl, col, mk in cfg_styles:
        sub = abl[abl["config"] == cfg_key].sort_values("epoch")
        eps = sub["epoch"].to_numpy()
        ax_e.plot(eps, sub["ref_val_acc"], color=col, ls=":", lw=1.1, marker=mk, ms=3.8,
                  markerfacecolor="white", markeredgecolor=col, markeredgewidth=0.9, alpha=0.88, zorder=3)
        ax_e.plot(eps, sub["qry_acc"], color=col, ls="-", lw=1.55, marker=mk, ms=4.3,
                  markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.45, zorder=4, label=lbl)

    ax_e.text(3.35, 1.015, "Ref val (95.5–96.9%)", fontsize=7.4, color="#333333", va="center", ha="left")
    ax_e.text(3.35, 0.275, "lr=5e-5 (0.259)", fontsize=7.4, color="#B83A2D", va="center", ha="left")
    ax_e.text(3.35, 0.145, "lr=2e-5 / 1e-5", fontsize=7.4, color="#6D28D9", va="center", ha="left")
    ax_e.text(6.6, 0.625, "Linear probe\n(0.54→0.44)", fontsize=7.4, color="#2E7D6F", va="bottom", ha="center")
    ax_e.text(7.2, 0.872, "Linear probe ref val", fontsize=7.4, color="#2E7D6F", va="top", ha="center")

    ax_e.set_xlim(0.6, 10.4)
    ax_e.set_ylim(0.05, 1.09)
    ax_e.set_xticks([1, 2, 3, 5, 8, 10])
    ax_e.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_e.tick_params(labelsize=7.6)
    ax_e.set_xlabel("Training epoch (reference scRNA-seq)", fontsize=8.4)
    ax_e.set_ylabel("Accuracy (dashed: ref; solid: ST)", fontsize=8.3)
    ax_e.grid(True, which="major", color="#EFEFEF", lw=0.65, zorder=0)

    sem_handles = [
        Line2D([0], [0], color="#222222", ls=":", lw=1.1, marker="o", ms=3.8, mfc="white", mec="#222222", label="Ref scRNA val"),
        Line2D([0], [0], color="#222222", ls="-", lw=1.5, marker="o", ms=4.2, mfc="#222222", mec="white", label="Slide-seq query"),
    ]
    ax_e.legend(handles=sem_handles, loc="lower right", frameon=False, fontsize=7.4, handlelength=1.6, handletextpad=0.32)

    # Bold 14.0 pt lowercase panel letters + regular 9.5 pt titles (True-Print 1x ladder)
    headers = [
        (0.012, 0.986, "a", "End-to-end annotation accuracy"),
        (0.562, 0.986, "b", "Class-balanced macro-F1"),
        (0.012, 0.616, "c", "Atlas 500k per-organ generalization across six unseen 2026 cohorts"),
        (0.012, 0.312, "d", "500k atlas accuracy–time–VRAM frontier"),
        (0.530, 0.312, "e", "Source overfitting under spatial shift (Aorta)"),
    ]
    for px, py, let, tit in headers:
        fig.text(px, py, let, fontsize=14.0, fontweight="bold", ha="left", va="top", color="#000000")
        if tit:
            fig.text(px + 0.028, py - 0.003, tit, fontsize=9.5, fontweight="normal", ha="left", va="top", color="#111111")

    pdf_p = f"{OUT}/FigR1_end2end_annotation.pdf"
    png_p = f"{OUT}/FigR1_end2end_annotation.png"
    fig.savefig(pdf_p, dpi=400)
    fig.savefig(png_p, dpi=400)
    plt.close(fig)
    print(f"\nSaved print-scale Nature-grade 5-panel Fig R1:\n  {pdf_p}\n  {png_p}")


if __name__ == "__main__":
    df_v3 = build_master_v3()
    plot_figr1(df_v3)
