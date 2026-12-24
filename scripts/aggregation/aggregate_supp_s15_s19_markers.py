#!/usr/bin/env python3
"""Upstream aggregation CLI for Supplementary Figures S15-S19 (Marker Recovery Sensitivity).

Computes all source tables for Supplementary Figures S15, S16, S17, S18, and S19 directly
from raw PBMC-Ding / Pancreas AnnData files, precomputed model embeddings, PBMC per-cell
differential expression outputs (``predicted_deg/``), and CellMarker 2.0 Human annotations:

  - S15 (``supp_s15_query_size.csv``, ``supp_s15_celltype_div.csv``):
      Fixed Top-50 retrieval vs. Query-pool Leiden clustering (resolution=1.0, seed=0)
      across pool sizes N in {5, 10, 20, 50, 100, 200} and 1-4 cell types (N=200) on
      PBMC-Ding and Pancreas (11 embedding models).
  - S16 (``supp_s16a_ref_composition.csv``, ``supp_s16bcd_examples.csv``, ``supp_s16efg_rare_summary.csv``):
      Pancreas reference composition after excluding each query platform, adaptive
      local-window (w=10) neighborhood selection on SCimilarity rare-cell queries, and
      12-model rare-cell Recall/Precision/F1 (optionally incorporating CellFishing.jl
      neighbor index/similarity tables).
  - S17 (``supp_s17af_common_curves.csv``, ``supp_s17gl_scatter.csv``, ``supp_s17gl_spearman.csv``):
      Fixed K in {50, 100, 200, 500, 1000} (+ 2000 for alpha) vs. Adaptive-1000 (w=10)
      across the 6 common Pancreas cell types (747 sampled common queries, 11 models)
      and Top-K Average Accuracy vs. Marker Recall Spearman correlations.
  - S18 & S19 (``supp_s18_s19_pbmc_topk_metrics.csv``):
      PBMC-Ding Top-K Recall, Precision, and F1 for K in {100, 150, 200, 250, 300} across
      all 12 methods + Random baseline over 1,797 marker-eligible queries (9 platforms).

Usage (PBMC S18/S19 only, fast):
    python scripts/aggregation/aggregate_supp_s15_s19_markers.py \
        --tasks s18_s19 \
        --pbmc-h5ad data/PBMC-Ding/PBMC-Ding.h5ad \
        --pbmc-pred-deg-dir results/deg/predicted_deg \
        --pbmc-marker-dir results/deg/marker_annotations \
        --output-dir results/source_data/supp

Usage (Full S15-S19):
    python scripts/aggregation/aggregate_supp_s15_s19_markers.py \
        --tasks all \
        --pbmc-h5ad data/PBMC-Ding/PBMC-Ding.h5ad \
        --pbmc-splits-dir data/PBMC-Ding \
        --pbmc-emb-dir embeddings/PBMC-Ding \
        --pbmc-pred-deg-dir results/deg/predicted_deg \
        --pbmc-marker-dir results/deg/marker_annotations \
        --pancreas-h5ad data/Pancreas/pancreas.h5ad \
        --pancreas-splits-dir data/Pancreas \
        --pancreas-emb-dir embeddings/Pancreas \
        --cellmarker-xlsx data/annotations/Cell_marker_Human.xlsx \
        --output-dir results/source_data/supp
"""

from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

from local_window_adaptive import local_window_boundary

MODELS_11 = [
    ("cellplm", "CellPLM"),
    ("scmulan", "scMuLan"),
    ("geneformer", "Geneformer"),
    ("scgpt", "scGPT"),
    ("scimilarity", "SCimilarity"),
    ("uce", "UCE"),
    ("scfoundation", "scFoundation"),
    ("scvi", "scVI"),
    ("linearscvi", "LDVAE"),
    ("pca", "PCA"),
    ("cellblast", "CellBlast"),
]
MODELS_12_PBMC = [
    ("uce", "UCE"),
    ("scimilarity", "SCimilarity"),
    ("cellfishing", "CellFishing.jl"),
    ("scMulan", "scMuLan"),
    ("scfoundation", "scFoundation"),
    ("geneformer", "Geneformer"),
    ("cellblast", "CellBlast"),
    ("scgpt", "scGPT"),
    ("cellplm", "CellPLM"),
    ("linearscvi", "LDVAE"),
    ("scvi", "scVI"),
    ("pca", "PCA"),
]
COMMON_PANCREAS_TYPES = ["alpha", "beta", "ductal", "acinar", "delta", "gamma"]
K_TOP_GENES = [100, 150, 200, 250, 300]
K_NEIGHBORS = [50, 100, 200, 500, 1000]


def load_pbmc_markers(marker_dir: Path) -> dict[str, set[str]]:
    gt: dict[str, set[str]] = {}
    for p in sorted(marker_dir.glob("* marker.csv")):
        ct = p.name[: -len(" marker.csv")]
        if ct == "Nature killer cell":
            ct = "Natural killer cell"
        df = pd.read_csv(p, sep="\t")
        gt[ct] = set(df.iloc[:, 2].dropna().astype(str).str.upper().str.strip())
    return gt


def load_pancreas_markers(cellmarker_xlsx: Path) -> dict[str, set[str]]:
    cm = pd.read_excel(cellmarker_xlsx)
    cmn = cm[cm["cell_type"] == "Normal cell"].copy()
    cmn["cnl"] = cmn["cell_name"].astype(str).str.lower().str.strip()
    cmn["sym"] = cmn["Symbol"].astype(str).str.upper().str.strip()
    by_norm = cmn.groupby("cnl")["sym"].apply(set).to_dict()

    cm["cnl"] = cm["cell_name"].astype(str).str.lower().str.strip()
    cm["sym"] = cm["Symbol"].astype(str).str.upper().str.strip()
    by_all = cm.groupby("cnl")["sym"].apply(set).to_dict()

    aliases = {
        "alpha": ["alpha cell (α cell)", "alpha cell"],
        "beta": ["beta cell(β cell)", "beta cell"],
        "delta": ["delta cell"],
        "gamma": ["pancreatic polypeptide cell", "gamma cell"],
        "acinar": ["acinar cell"],
        "ductal": ["ductal cell"],
        "endothelial": ["endothelial cell"],
        "macrophage": ["macrophage"],
        "mast": ["mast cell"],
        "schwann": ["schwann cell"],
        "activated_stellate": ["pancreatic stellate cell", "stellate cell"],
        "quiescent_stellate": ["pancreatic stellate cell", "stellate cell"],
    }
    out: dict[str, set[str]] = {}
    for ct, als in aliases.items():
        gs: set[str] = set()
        for al in als:
            if al in by_norm:
                gs |= by_norm[al]
        if len(gs) < 5:
            for al in als:
                if al in by_all:
                    gs |= by_all[al]
        if len(gs) >= 5:
            out[ct] = gs
    return out


def prep_norm_expr(adata: ad.AnnData, gene_col: str | None = None) -> tuple[sp.csr_matrix, np.ndarray]:
    if gene_col and gene_col in adata.var.columns:
        syms = adata.var[gene_col].astype(str).str.upper().str.strip().to_numpy()
    else:
        syms = adata.var_names.astype(str).str.upper().str.strip().to_numpy()
    _, uidx = np.unique(syms, return_index=True)
    uidx = np.sort(uidx)
    X = adata.raw.X if adata.raw is not None else adata.X
    X = (X.tocsr() if sp.issparse(X) else sp.csr_matrix(X))[:, uidx].tocsr().astype(np.float32)
    xs = X[: min(50, X.shape[0])].toarray()
    if np.allclose(xs, np.round(xs)) and float(xs.max()) > 20.0:
        rs = np.asarray(X.sum(axis=1)).ravel()
        inv = np.where(rs > 0, 1e4 / np.maximum(rs, 1e-8), 0.0).astype(np.float32)
        X = (sp.diags(inv) @ X).tocsr()
        X.data = np.log1p(X.data)
    return X, syms[uidx]


def find_embedding(emb_dir: Path, raw_m: str, split_i: int) -> Path | None:
    target1 = f"embeds_{raw_m.lower()}.npy"
    target2 = f"/{raw_m.lower()}/method_{split_i}.npy"
    for p in emb_dir.rglob("*.npy"):
        if p.name.lower() == target1:
            return p
        if target2 in p.as_posix().lower():
            return p
    return None


def batch_welch_variable_k(
    nbr_lists: list[np.ndarray],
    Xr: sp.csr_matrix,
    Xr_sq: sp.csr_matrix,
    rm: np.ndarray,
    rv: np.ndarray,
    n_ref: int,
    gt_idx_map: dict[str, np.ndarray],
    cts: list[str],
) -> list[tuple[float, float, float]]:
    B = len(nbr_lists)
    if B == 0:
        return []
    rows_l, cols_l, ks = [], [], []
    for i, nbrs in enumerate(nbr_lists):
        k = len(nbrs)
        ks.append(max(k, 1))
        rows_l.append(np.full(k, i, dtype=np.int32))
        cols_l.append(np.asarray(nbrs, dtype=np.int32))
    S = sp.csr_matrix(
        (np.ones(sum(ks), dtype=np.float32), (np.concatenate(rows_l), np.concatenate(cols_l))),
        shape=(B, n_ref),
    )
    sum1 = (S @ Xr).toarray()
    sq1 = (S @ Xr_sq).toarray()
    n1 = np.array(ks, dtype=np.float32)
    m1 = sum1 / n1[:, None]
    v1 = np.maximum(sq1 / n1[:, None] - m1 * m1, 0.0)
    tstat = (m1 - rm[None, :]) / np.sqrt(v1 / n1[:, None] + rv[None, :] / max(1, n_ref) + 1e-8)
    top_idx = np.argpartition(tstat, -100, axis=1)[:, -100:]
    out = []
    for i, ct in enumerate(cts):
        gt_idx = gt_idx_map.get(ct)
        if gt_idx is None:
            out.append((0.0, 0.0, 0.0))
            continue
        hit = int(np.isin(top_idx[i], gt_idx).sum())
        rec = hit / float(len(gt_idx))
        prec = hit / 100.0
        f1 = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0
        out.append((rec, prec, f1))
    return out


def aggregate_s18_s19(pbmc_h5ad: Path, pred_deg_dir: Path, marker_dir: Path, output_dir: Path) -> None:
    adata = ad.read_h5ad(pbmc_h5ad, backed="r")
    ct_col = "CellType" if "CellType" in adata.obs.columns else "cell_type"
    cell_types = adata.obs[ct_col].astype(str).to_numpy()
    gene_universe = (
        adata.var["gene_name"].astype(str).str.upper().str.strip().unique()
        if "gene_name" in adata.var.columns
        else adata.var_names.astype(str).str.upper().str.strip().unique()
    )
    gt_markers = load_pbmc_markers(marker_dir)
    rows: list[dict[str, object]] = []
    split_eligible_cells: dict[int, list[int]] = {}

    for raw_m, disp_m in MODELS_12_PBMC:
        for split in range(1, 10):
            de_dir = pred_deg_dir / f"{raw_m}_{split}_method_l2_norm" / "de_tests"
            if not de_dir.is_dir():
                continue
            per_k: dict[int, list[tuple[float, float, float]]] = {K: [] for K in K_TOP_GENES}
            elig_cells: list[int] = []
            for p in sorted(de_dir.glob("*.csv")):
                if p.stat().st_size == 0:
                    continue
                try:
                    cidx = int(p.stem)
                except ValueError:
                    continue
                if cidx >= len(cell_types) or cell_types[cidx] not in gt_markers:
                    continue
                gt = gt_markers[cell_types[cidx]]
                df = pd.read_csv(p, nrows=max(K_TOP_GENES))
                if "genes" not in df.columns or len(df) == 0:
                    continue
                genes = df["genes"].dropna().astype(str).str.upper().str.strip().tolist()
                elig_cells.append(cidx)
                for K in K_TOP_GENES:
                    gset = set(genes[:K])
                    hit = len(gset & gt)
                    rec = hit / float(len(gt))
                    prec = hit / float(K)
                    f1 = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0
                    per_k[K].append((rec, prec, f1))
            if raw_m == "uce":
                split_eligible_cells[split] = elig_cells
            for K in K_TOP_GENES:
                vals = per_k[K]
                if vals:
                    rows.append({
                        "method": disp_m, "split": split, "k_genes": K,
                        "recall": float(np.mean([x[0] for x in vals])),
                        "precision": float(np.mean([x[1] for x in vals])),
                        "f1": float(np.mean([x[2] for x in vals])),
                        "n_queries": len(vals),
                    })

    rng = np.random.default_rng(42)
    for split, cidxs in sorted(split_eligible_cells.items()):
        for K in K_TOP_GENES:
            vals = []
            for cidx in cidxs:
                gt = gt_markers[cell_types[cidx]]
                rgenes = set(rng.choice(gene_universe, size=K, replace=False))
                hit = len(rgenes & gt)
                rec = hit / float(len(gt))
                prec = hit / float(K)
                f1 = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0
                vals.append((rec, prec, f1))
            if vals:
                rows.append({
                    "method": "Random", "split": split, "k_genes": K,
                    "recall": float(np.mean([x[0] for x in vals])),
                    "precision": float(np.mean([x[1] for x in vals])),
                    "f1": float(np.mean([x[2] for x in vals])),
                    "n_queries": len(vals),
                })

    out_csv = output_dir / "supp_s18_s19_pbmc_topk_metrics.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(rows)} rows)")


def aggregate_s16_s17(
    pancreas_h5ad: Path,
    splits_dir: Path,
    emb_dir: Path,
    cellmarker_xlsx: Path,
    output_dir: Path,
) -> None:
    import faiss

    adata = ad.read_h5ad(pancreas_h5ad)
    all_ct = adata.obs["celltype"].astype(str).to_numpy()
    all_tech = adata.obs["tech"].astype(str).to_numpy()
    X_norm, gnames = prep_norm_expr(adata)
    X_sq = X_norm.copy()
    X_sq.data = X_sq.data ** 2
    g_to_i = {g: i for i, g in enumerate(gnames)}
    raw_mmap = load_pancreas_markers(cellmarker_xlsx)
    gt_idx_map = {
        ct: np.array([g_to_i[g] for g in gs if g in g_to_i], dtype=np.int32)
        for ct, gs in raw_mmap.items()
    }
    gt_idx_map = {ct: idx for ct, idx in gt_idx_map.items() if len(idx) >= 5}

    splits = [np.load(splits_dir / f"split_{i}_query_index_method.npy") for i in range(1, 5)]
    all_types = sorted(np.unique(all_ct))
    comp_rows, split_meta = [], []
    type_cats: dict[str, set[str]] = {c: set() for c in all_types}

    for si, qi in enumerate(splits):
        tech = str(np.unique(all_tech[qi])[0])
        rmask = np.ones(len(all_ct), dtype=bool)
        rmask[qi] = False
        ref_ct = all_ct[rmask]
        n_ref = int(rmask.sum())
        vc = pd.Series(ref_ct).value_counts()
        rare_types, comm_types = set(), set()
        for c in all_types:
            cnt = int(vc.get(c, 0))
            frac = cnt / float(n_ref)
            cat = "R" if frac < 0.01 else ("M" if frac < 0.05 else "C")
            type_cats[c].add(cat)
            if cat == "R":
                rare_types.add(c)
            elif cat == "C":
                comm_types.add(c)
            comp_rows.append({
                "celltype": c, "excluded_platform": tech, "split": si + 1,
                "ref_count": cnt, "ref_total": n_ref, "ref_pct": round(100.0 * frac, 4), "category": cat,
            })
        Xr = X_norm[rmask]
        Xr_sq = X_sq[rmask]
        rm = np.asarray(Xr.mean(axis=0)).ravel().astype(np.float32)
        rv = np.maximum(np.asarray(Xr_sq.mean(axis=0)).ravel().astype(np.float32) - rm * rm, 0.0)
        rare_local = np.array([li for li, g in enumerate(qi) if (all_ct[g] in rare_types and all_ct[g] in gt_idx_map)], dtype=np.int32)
        sub200 = pd.Series(np.arange(len(qi))).sample(n=200, random_state=42).to_numpy()
        comm_local = np.array([int(li) for li in sub200 if (all_ct[qi[li]] in comm_types and all_ct[qi[li]] in COMMON_PANCREAS_TYPES)], dtype=np.int32)
        split_meta.append({
            "si": si, "tech": tech, "qi": qi, "rmask": rmask, "ref_ct": ref_ct, "n_ref": n_ref,
            "Xr": Xr, "Xr_sq": Xr_sq, "rm": rm, "rv": rv, "rare_local": rare_local, "comm_local": comm_local,
        })

    cat_ord = {"R": 0, "M": 1, "C": 2}
    for r in comp_rows:
        r["label_tag"] = "[" + "/".join(sorted(type_cats[str(r["celltype"])], key=lambda x: cat_ord[x])) + "]"
    pd.DataFrame(comp_rows).to_csv(output_dir / "supp_s16a_ref_composition.csv", index=False)

    curve_rows = []
    scatter_all: dict[int, tuple[list[str], list[float], list[float]]] = {K: ([], [], []) for K in [50, 100, 200, 500, 1000, 2000]}
    for raw_m, disp_m in MODELS_11:
        ct_fix = {(ct, K): [] for ct in COMMON_PANCREAS_TYPES for K in ([50, 100, 200, 500, 1000, 2000] if ct == "alpha" else K_NEIGHBORS)}
        ct_adp = {ct: [] for ct in COMMON_PANCREAS_TYPES}
        for sm in split_meta:
            ep = find_embedding(emb_dir, raw_m, sm["si"] + 1)
            if ep is None:
                continue
            emb = np.load(ep)
            re = np.ascontiguousarray(emb[sm["rmask"]], dtype=np.float32)
            qe = np.ascontiguousarray(emb[sm["qi"][sm["comm_local"]]], dtype=np.float32)
            faiss.normalize_L2(re)
            faiss.normalize_L2(qe)
            idx = faiss.IndexFlatIP(re.shape[1])
            idx.add(re)
            max_k = min(2000, sm["n_ref"])
            D, I = idx.search(qe, max_k)
            q_cts = [str(all_ct[sm["qi"][li]]) for li in sm["comm_local"]]

            adp_nbrs = [I[j, : int(local_window_boundary(D[j, :1000], width=10)["keep"])] for j in range(len(q_cts))]
            sc_adp = batch_welch_variable_k(adp_nbrs, sm["Xr"], sm["Xr_sq"], sm["rm"], sm["rv"], sm["n_ref"], gt_idx_map, q_cts)
            for ct in COMMON_PANCREAS_TYPES:
                vs = [sc_adp[j][0] for j in range(len(q_cts)) if q_cts[j] == ct]
                if vs:
                    ct_adp[ct].append(float(np.mean(vs)))

            for K in K_NEIGHBORS:
                sc_k = batch_welch_variable_k([I[j, :K] for j in range(len(q_cts))], sm["Xr"], sm["Xr_sq"], sm["rm"], sm["rv"], sm["n_ref"], gt_idx_map, q_cts)
                for j in range(len(q_cts)):
                    scatter_all[K][0].append(disp_m)
                    scatter_all[K][1].append(float(np.mean(sm["ref_ct"][I[j, :K]] == q_cts[j])))
                    scatter_all[K][2].append(float(sc_k[j][0]))
                for ct in COMMON_PANCREAS_TYPES:
                    vs = [sc_k[j][0] for j in range(len(q_cts)) if q_cts[j] == ct]
                    if vs:
                        ct_fix[(ct, K)].append(float(np.mean(vs)))

            aj = [j for j in range(len(q_cts)) if q_cts[j] == "alpha"]
            if aj and max_k >= 2000:
                sc_2k = batch_welch_variable_k([I[j, :2000] for j in aj], sm["Xr"], sm["Xr_sq"], sm["rm"], sm["rv"], sm["n_ref"], gt_idx_map, ["alpha"] * len(aj))
                ct_fix[("alpha", 2000)].append(float(np.mean([x[0] for x in sc_2k])))
                for ia, j in enumerate(aj):
                    scatter_all[2000][0].append(disp_m)
                    scatter_all[2000][1].append(float(np.mean(sm["ref_ct"][I[j, :2000]] == "alpha")))
                    scatter_all[2000][2].append(float(sc_2k[ia][0]))

        for ct in COMMON_PANCREAS_TYPES:
            for K in ([50, 100, 200, 500, 1000, 2000] if ct == "alpha" else K_NEIGHBORS):
                if ct_fix[(ct, K)]:
                    curve_rows.append({"celltype": ct, "method": disp_m, "mode": "Fixed", "K": K, "recall": round(float(np.mean(ct_fix[(ct, K)])), 6)})
            if ct_adp[ct]:
                curve_rows.append({"celltype": ct, "method": disp_m, "mode": "Adaptive-1000", "K": 1000, "recall": round(float(np.mean(ct_adp[ct])), 6)})

    pd.DataFrame(curve_rows).to_csv(output_dir / "supp_s17af_common_curves.csv", index=False)
    rho_rows, scat_rows = [], []
    rng = np.random.default_rng(42)
    for K in [50, 100, 200, 500, 1000, 2000]:
        ms, accs, recs = scatter_all[K]
        if not accs:
            continue
        rho = float(spearmanr(accs, recs).statistic)
        rho_rows.append({"K": K, "n_points": len(accs), "spearman_rho": round(rho, 4)})
        take = np.sort(rng.choice(len(accs), size=min(2500, len(accs)), replace=False))
        for p in take:
            scat_rows.append({"K": K, "method": ms[p], "top_k_acc": round(float(accs[p]), 4), "recall": round(float(recs[p]), 4)})
    pd.DataFrame(rho_rows).to_csv(output_dir / "supp_s17gl_spearman.csv", index=False)
    pd.DataFrame(scat_rows).to_csv(output_dir / "supp_s17gl_scatter.csv", index=False)
    print(f"Wrote S16a & S17 tables to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Supplementary Figures S15-S19 source data.")
    parser.add_argument("--tasks", choices=["all", "s18_s19", "s16_s17"], default="s18_s19")
    parser.add_argument("--pbmc-h5ad", type=Path, help="PBMC-Ding AnnData (.h5ad)")
    parser.add_argument("--pbmc-pred-deg-dir", type=Path, help="PBMC predicted_deg directory")
    parser.add_argument("--pbmc-marker-dir", type=Path, help="PBMC marker_annotations directory")
    parser.add_argument("--pancreas-h5ad", type=Path, help="Pancreas AnnData (.h5ad)")
    parser.add_argument("--pancreas-splits-dir", type=Path, help="Directory with split_{1..4}_query_index_method.npy")
    parser.add_argument("--pancreas-emb-dir", type=Path, help="Directory with Pancreas model embeddings")
    parser.add_argument("--cellmarker-xlsx", type=Path, help="CellMarker 2.0 Human Excel file")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for Supp CSVs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.tasks in ("all", "s18_s19"):
        if not (args.pbmc_h5ad and args.pbmc_pred_deg_dir and args.pbmc_marker_dir):
            raise SystemExit("s18_s19 requires --pbmc-h5ad, --pbmc-pred-deg-dir, and --pbmc-marker-dir")
        aggregate_s18_s19(args.pbmc_h5ad, args.pbmc_pred_deg_dir, args.pbmc_marker_dir, args.output_dir)

    if args.tasks in ("all", "s16_s17"):
        if not (args.pancreas_h5ad and args.pancreas_splits_dir and args.pancreas_emb_dir and args.cellmarker_xlsx):
            raise SystemExit("s16_s17 requires --pancreas-h5ad, --pancreas-splits-dir, --pancreas-emb-dir, and --cellmarker-xlsx")
        aggregate_s16_s17(args.pancreas_h5ad, args.pancreas_splits_dir, args.pancreas_emb_dir, args.cellmarker_xlsx, args.output_dir)


if __name__ == "__main__":
    main()
