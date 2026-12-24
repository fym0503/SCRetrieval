#!/usr/bin/env python3
"""Complete upstream aggregation CLI for Supplementary Figures S15-S19 (Marker Recovery Sensitivity).

Regenerates every bundled source CSV for Supplementary Figures S15, S16, S17, S18, and S19
directly from raw PBMC-Ding / Pancreas AnnData files, precomputed model embeddings,
CellFishing.jl neighbor/similarity exports, PBMC per-cell differential expression outputs
(``predicted_deg/``), and CellMarker 2.0 Human annotations:

  - ``--tasks s15`` -> ``supp_s15_query_size.csv``, ``supp_s15_celltype_div.csv``
      Fixed Top-50 retrieval vs. query-pool Leiden clustering (``resolution=1.0``, ``seed=0``,
      ``k=min(15, N-1)`` Euclidean kNN on L2-normalized embeddings) across pool sizes
      N in {5, 10, 20, 50, 100, 200} and 1-4 cell types (N=200) on PBMC-Ding and Pancreas.
  - ``--tasks s16_s17`` -> ``supp_s16a_ref_composition.csv``, ``supp_s16bcd_examples.csv``,
      ``supp_s16efg_rare_summary.csv``, ``supp_s17af_common_curves.csv``,
      ``supp_s17gl_scatter.csv``, ``supp_s17gl_spearman.csv``
      Pancreas reference composition, SCimilarity rare-cell adaptive examples (w=10),
      12-model rare-cell Recall/Precision/F1 (incl. optional CellFishing.jl exports via
      ``model_inference/cellfishing/run_cellfishing_with_similarities.jl``), and 6 common
      Pancreas cell types (747 sampled common queries) across Fixed K vs. Adaptive-1000.
  - ``--tasks s18_s19`` -> ``supp_s18_s19_pbmc_topk_metrics.csv``
      PBMC-Ding Top-K Recall, Precision, and F1 for K in {100, 150, 200, 250, 300} across
      all 12 retrieval methods + Random baseline over 1,797 marker-eligible queries.

Examples:
    # S15: Limited query numbers & cell-type diversity (PBMC + Pancreas)
    python scripts/aggregation/aggregate_supp_s15_s19_markers.py \
        --tasks s15 \
        --pbmc-h5ad data/PBMC-Ding/PBMC-Ding.h5ad \
        --pbmc-splits-dir data/PBMC-Ding \
        --pbmc-emb-dir embeddings/PBMC-Ding \
        --pbmc-marker-dir results/deg/marker_annotations \
        --pancreas-h5ad data/Pancreas/pancreas.h5ad \
        --pancreas-splits-dir data/Pancreas \
        --pancreas-emb-dir embeddings/Pancreas \
        --cellmarker-xlsx data/annotations/Cell_marker_Human.xlsx \
        --output-dir results/source_data/supp

    # S16 & S17: Pancreas adaptive rare-cell & common-cell neighborhoods
    python scripts/aggregation/aggregate_supp_s15_s19_markers.py \
        --tasks s16_s17 \
        --pancreas-h5ad data/Pancreas/pancreas.h5ad \
        --pancreas-splits-dir data/Pancreas \
        --pancreas-emb-dir embeddings/Pancreas \
        --cellmarker-xlsx data/annotations/Cell_marker_Human.xlsx \
        --cellfishing-dir results/cellfishing_pancreas \
        --output-dir results/source_data/supp

    # S18 & S19: PBMC Top-K (100-300) Recall, Precision, F1 & Spearman agreement
    python scripts/aggregation/aggregate_supp_s15_s19_markers.py \
        --tasks s18_s19 \
        --pbmc-h5ad data/PBMC-Ding/PBMC-Ding.h5ad \
        --pbmc-pred-deg-dir results/deg/predicted_deg \
        --pbmc-marker-dir results/deg/marker_annotations \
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
POOL_SIZES = [5, 10, 20, 50, 100, 200]
CT_COUNTS = [1, 2, 3, 4]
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


def faiss_cosine_search(ref_emb: np.ndarray, qry_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    import faiss

    re = np.ascontiguousarray(ref_emb, dtype=np.float32)
    qe = np.ascontiguousarray(qry_emb, dtype=np.float32)
    faiss.normalize_L2(re)
    faiss.normalize_L2(qe)
    index = faiss.IndexFlatIP(re.shape[1])
    index.add(re)
    return index.search(qe, k)


def batch_welch_top100(
    sum1: np.ndarray,
    sq1: np.ndarray,
    n1: np.ndarray,
    bg_mean: np.ndarray,
    bg_var: np.ndarray,
    n_bg: int,
    gt_idx_map: dict[str, np.ndarray],
    cts: list[str],
) -> list[tuple[float, float, float]]:
    m1 = sum1 / n1[:, None]
    v1 = np.maximum(sq1 / n1[:, None] - m1 * m1, 0.0)
    tstat = (m1 - bg_mean[None, :]) / np.sqrt(v1 / n1[:, None] + bg_var[None, :] / max(1, n_bg) + 1e-8)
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
    return batch_welch_top100(sum1, sq1, np.array(ks, dtype=np.float32), rm, rv, n_ref, gt_idx_map, cts)


def leiden_cluster_pool(emb_pool: np.ndarray) -> np.ndarray:
    """S15 query clustering: L2-normalized embeddings, Euclidean kNN k=min(15, N-1), Leiden res=1.0, seed=0."""
    import igraph as ig
    import leidenalg

    N = len(emb_pool)
    if N < 3:
        return np.zeros(N, dtype=int)
    E = np.ascontiguousarray(emb_pool, dtype=np.float32)
    E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    k = min(15, N - 1)
    dist = np.sqrt(np.maximum(2.0 - 2.0 * np.clip(E @ E.T, -1.0, 1.0), 0.0))
    np.fill_diagonal(dist, np.inf)
    edges = set()
    for i in range(N):
        for j in np.argpartition(dist[i], k)[:k]:
            jj = int(j)
            edges.add((i, jj) if i < jj else (jj, i))
    g = ig.Graph(n=N, edges=list(edges), directed=False)
    part = leidenalg.find_partition(g, leidenalg.RBConfigurationVertexPartition, resolution_parameter=1.0, seed=0)
    return np.array(part.membership, dtype=int)


def eval_leiden_pool(
    X_pool: sp.csr_matrix,
    X_pool_sq: sp.csr_matrix,
    emb_pool: np.ndarray,
    ct_pool: np.ndarray,
    target_local_idx: np.ndarray,
    gt_idx_map: dict[str, np.ndarray],
) -> list[tuple[float, float, float]]:
    labels = leiden_cluster_pool(emb_pool)
    uniq_c = np.unique(labels)
    if len(uniq_c) < 2:
        return [(0.0, 0.0, 0.0) for _ in target_local_idx]
    N = X_pool.shape[0]
    sum_all = np.asarray(X_pool.sum(axis=0)).ravel().astype(np.float32)
    sq_all = np.asarray(X_pool_sq.sum(axis=0)).ravel().astype(np.float32)
    C = len(uniq_c)
    c_to_row = {int(c): r for r, c in enumerate(uniq_c)}
    rows = np.array([c_to_row[int(l)] for l in labels], dtype=np.int32)
    ind = sp.csr_matrix((np.ones(N, dtype=np.float32), (rows, np.arange(N, dtype=np.int32))), shape=(C, N))
    csum = (ind @ X_pool).toarray()
    csq = (ind @ X_pool_sq).toarray()
    counts = np.bincount(rows, minlength=C).astype(np.float32)

    cluster_top100: dict[int, np.ndarray | None] = {}
    for r, c in enumerate(uniq_c):
        nc = float(counts[r])
        nb = float(N) - nc
        if nc < 1 or nb < 1:
            cluster_top100[int(c)] = None
            continue
        m1 = csum[r] / nc
        v1 = np.maximum(csq[r] / nc - m1 * m1, 0.0)
        m2 = (sum_all - csum[r]) / nb
        v2 = np.maximum((sq_all - csq[r]) / nb - m2 * m2, 0.0)
        tstat = (m1 - m2) / np.sqrt(v1 / nc + v2 / nb + 1e-8)
        cluster_top100[int(c)] = np.argpartition(tstat, -100)[-100:]

    out = []
    for li in target_local_idx:
        gt_idx = gt_idx_map.get(str(ct_pool[li]))
        top100 = cluster_top100.get(int(labels[li]))
        if gt_idx is None or top100 is None:
            out.append((0.0, 0.0, 0.0))
        else:
            hit = int(np.isin(top100, gt_idx).sum())
            rec = hit / float(len(gt_idx))
            prec = hit / 100.0
            f1 = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0
            out.append((rec, prec, f1))
    return out


def aggregate_s15(
    pbmc_h5ad: Path,
    pbmc_splits_dir: Path,
    pbmc_emb_dir: Path,
    pbmc_marker_dir: Path,
    pancreas_h5ad: Path,
    pancreas_splits_dir: Path,
    pancreas_emb_dir: Path,
    cellmarker_xlsx: Path,
    output_dir: Path,
    n_reps: int = 6,
) -> None:
    pbmc_markers = load_pbmc_markers(pbmc_marker_dir)
    pan_markers = load_pancreas_markers(cellmarker_xlsx)
    size_rows: list[dict[str, object]] = []
    div_rows: list[dict[str, object]] = []

    configs = [
        ("PBMC", pbmc_h5ad, pbmc_splits_dir, pbmc_emb_dir, "CellType", "gene_name", 9, pbmc_markers),
        ("Pancreas", pancreas_h5ad, pancreas_splits_dir, pancreas_emb_dir, "celltype", None, 4, pan_markers),
    ]
    for ds_name, h5_path, splits_dir, emb_dir, ct_col, gene_col, n_splits, raw_mmap in configs:
        adata = ad.read_h5ad(h5_path)
        cc = ct_col if ct_col in adata.obs.columns else next(c for c in ["CellType", "celltype", "cell_type"] if c in adata.obs.columns)
        all_ct = adata.obs[cc].astype(str).to_numpy()
        X_norm, gnames = prep_norm_expr(adata, gene_col=gene_col)
        X_sq = X_norm.copy()
        X_sq.data = X_sq.data ** 2

        g_to_i = {g: i for i, g in enumerate(gnames)}
        gt_idx_map = {
            ct: np.array([g_to_i[g] for g in gs if g in g_to_i], dtype=np.int32)
            for ct, gs in raw_mmap.items()
        }
        gt_idx_map = {ct: idx for ct, idx in gt_idx_map.items() if len(idx) >= 5}
        elig_cts = list(gt_idx_map.keys())
        splits = [np.load(splits_dir / f"split_{i}_query_index_method.npy") for i in range(1, n_splits + 1)]

        rng = np.random.default_rng(42)
        size_cohorts: dict[tuple[int, int, int], np.ndarray] = {}
        div_cohorts: dict[tuple[int, str], tuple[np.ndarray, dict[int, np.ndarray]]] = {}
        split_needed: dict[int, set[int]] = {si: set() for si in range(n_splits)}

        for si, qi in enumerate(splits):
            qct = all_ct[qi]
            elig_local = np.where(np.isin(qct, elig_cts))[0]
            for N in POOL_SIZES:
                if len(elig_local) < N:
                    continue
                for rep in range(n_reps):
                    pool = rng.choice(elig_local, size=N, replace=False)
                    size_cohorts[(si, N, rep)] = pool
                    split_needed[si].update(pool[: min(len(pool), 25)].tolist())

            vc = pd.Series(qct[elig_local]).value_counts()
            abund_cts = [ct for ct, cnt in vc.items() if cnt >= 50]
            if len(abund_cts) >= 4:
                for tct in abund_cts[:4]:
                    t_idx = np.where(qct == tct)[0]
                    if len(t_idx) < 200:
                        continue
                    target_50 = rng.choice(t_idx, size=50, replace=False)
                    rem_t = np.setdiff1d(t_idx, target_50)
                    other_cts = [c for c in abund_cts if c != tct][:3]
                    o0, o1, o2 = [np.where(qct == c)[0] for c in other_cts]
                    if len(o0) >= 100 and len(o1) >= 66 and len(o2) >= 50:
                        pools = {
                            1: np.concatenate([target_50, rng.choice(rem_t, size=150, replace=False)]),
                            2: np.concatenate([target_50, rng.choice(rem_t, size=50, replace=False), rng.choice(o0, size=100, replace=False)]),
                            3: np.concatenate([target_50, rng.choice(rem_t, size=17, replace=False), rng.choice(o0, size=67, replace=False), rng.choice(o1, size=66, replace=False)]),
                            4: np.concatenate([target_50, rng.choice(o0, size=50, replace=False), rng.choice(o1, size=50, replace=False), rng.choice(o2, size=50, replace=False)]),
                        }
                        div_cohorts[(si, tct)] = (target_50, pools)
                        split_needed[si].update(target_50[:25].tolist())

        # Zero-copy split background statistics
        sum_all = np.asarray(X_norm.sum(axis=0)).ravel().astype(np.float64)
        sq_all = np.asarray(X_sq.sum(axis=0)).ravel().astype(np.float64)
        n_total = X_norm.shape[0]
        split_cache = {}
        for si, qi in enumerate(splits):
            rmask = np.ones(n_total, dtype=bool)
            rmask[qi] = False
            ref_gidx = np.where(rmask)[0].astype(np.int32)
            n_ref = len(ref_gidx)
            Xq = X_norm[qi]
            Xq_sq = X_sq[qi]
            q_sum = np.asarray(Xq.sum(axis=0)).ravel().astype(np.float64)
            q_sq = np.asarray(Xq_sq.sum(axis=0)).ravel().astype(np.float64)
            rm = ((sum_all - q_sum) / n_ref).astype(np.float32)
            rv = np.maximum(((sq_all - q_sq) / n_ref) - rm.astype(np.float64) ** 2, 0.0).astype(np.float32)
            split_cache[si] = (rmask, ref_gidx, rm, rv, n_ref, Xq, Xq_sq, np.array(sorted(split_needed[si]), dtype=np.int32))

        for raw_m, disp_m in MODELS_11:
            sz_acc = {(N, mode): ([], [], []) for N in POOL_SIZES for mode in ("Fixed Top50", "Query clustering")}
            dv_acc = {(C, mode): ([], [], []) for C in CT_COUNTS for mode in ("Fixed Top50", "Query clustering")}
            for si, qi in enumerate(splits):
                ep = find_embedding(emb_dir, raw_m, si + 1)
                if ep is None:
                    continue
                emb = np.load(ep)
                if len(emb) != len(all_ct):
                    continue
                rmask, ref_gidx, rm, rv, n_ref, Xq, Xq_sq, needed = split_cache[si]
                q_emb, q_ct = emb[qi], all_ct[qi]
                ret_map: dict[int, tuple[float, float, float]] = {}
                if len(needed) > 0:
                    _, I50 = faiss_cosine_search(emb[rmask], q_emb[needed], 50)
                    B = len(needed)
                    rows = np.repeat(np.arange(B, dtype=np.int32), 50)
                    cols = ref_gidx[I50.ravel()]
                    S = sp.csr_matrix((np.ones(B * 50, dtype=np.float32), (rows, cols)), shape=(B, n_total))
                    sc_ret = batch_welch_top100(
                        (S @ X_norm).toarray(), (S @ X_sq).toarray(), np.full(B, 50.0, dtype=np.float32),
                        rm, rv, n_ref, gt_idx_map, [str(q_ct[li]) for li in needed],
                    )
                    for li, sc in zip(needed, sc_ret):
                        ret_map[int(li)] = sc

                for N in POOL_SIZES:
                    r_f, p_f, f_f, r_c, p_c, f_c = [], [], [], [], [], []
                    for rep in range(n_reps):
                        pool = size_cohorts.get((si, N, rep))
                        if pool is None:
                            continue
                        eval_sub = np.arange(min(len(pool), 25))
                        cl_res = eval_leiden_pool(Xq[pool], Xq_sq[pool], q_emb[pool], q_ct[pool], eval_sub, gt_idx_map)
                        for ei, (rc, pc, fc) in zip(eval_sub, cl_res):
                            rf, pf, ff = ret_map[int(pool[ei])]
                            r_f.append(rf); p_f.append(pf); f_f.append(ff)
                            r_c.append(rc); p_c.append(pc); f_c.append(fc)
                    if r_f:
                        for idx_m, arr in enumerate([r_f, p_f, f_f]):
                            sz_acc[(N, "Fixed Top50")][idx_m].append(float(np.mean(arr)))
                        for idx_m, arr in enumerate([r_c, p_c, f_c]):
                            sz_acc[(N, "Query clustering")][idx_m].append(float(np.mean(arr)))

                for (csi, _), (target_50, pools) in div_cohorts.items():
                    if csi != si:
                        continue
                    eval_sub = np.arange(min(len(target_50), 25))
                    r_scores = [ret_map[int(target_50[ei])] for ei in eval_sub]
                    rf_m = float(np.mean([x[0] for x in r_scores]))
                    pf_m = float(np.mean([x[1] for x in r_scores]))
                    ff_m = float(np.mean([x[2] for x in r_scores]))
                    for C in CT_COUNTS:
                        pool = pools[C]
                        cl_res = eval_leiden_pool(Xq[pool], Xq_sq[pool], q_emb[pool], q_ct[pool], eval_sub, gt_idx_map)
                        dv_acc[(C, "Fixed Top50")][0].append(rf_m)
                        dv_acc[(C, "Fixed Top50")][1].append(pf_m)
                        dv_acc[(C, "Fixed Top50")][2].append(ff_m)
                        dv_acc[(C, "Query clustering")][0].append(float(np.mean([x[0] for x in cl_res])))
                        dv_acc[(C, "Query clustering")][1].append(float(np.mean([x[1] for x in cl_res])))
                        dv_acc[(C, "Query clustering")][2].append(float(np.mean([x[2] for x in cl_res])))

            for (N, mode), (rs, ps, fs) in sz_acc.items():
                if rs:
                    size_rows.append({"dataset": ds_name, "method": disp_m, "query_size": N, "approach": mode, "recall": round(float(np.mean(rs)), 6), "precision": round(float(np.mean(ps)), 6), "f1": round(float(np.mean(fs)), 6)})
            for (C, mode), (rs, ps, fs) in dv_acc.items():
                if rs:
                    div_rows.append({"dataset": ds_name, "method": disp_m, "n_celltypes": C, "approach": mode, "recall": round(float(np.mean(rs)), 6), "precision": round(float(np.mean(ps)), 6), "f1": round(float(np.mean(fs)), 6)})

    pd.DataFrame(size_rows).to_csv(output_dir / "supp_s15_query_size.csv", index=False)
    pd.DataFrame(div_rows).to_csv(output_dir / "supp_s15_celltype_div.csv", index=False)
    print(f"Wrote S15 tables ({len(size_rows)} size rows, {len(div_rows)} div rows) -> {output_dir}")


def aggregate_s16_s17(
    pancreas_h5ad: Path,
    splits_dir: Path,
    emb_dir: Path,
    cellmarker_xlsx: Path,
    output_dir: Path,
    cellfishing_dir: Path | None = None,
) -> None:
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

    # S16b-d (SCimilarity rare examples) & S16e-g (all 12 models incl. optional CellFishing.jl)
    total_rare = sum(len(sm["rare_local"]) for sm in split_meta)
    rare_summary_rows, example_rows = [], []
    models_s16 = list(MODELS_11) + ([("cellfishing", "CellFishing.jl")] if cellfishing_dir else [])

    for raw_m, disp_m in models_s16:
        plat_scores: dict[str, list[tuple[float, float, float]]] = {"Fixed Top50": [], "Adaptive": []}
        for sm in split_meta:
            si, qi, rq_local = sm["si"], sm["qi"], sm["rare_local"]
            if len(rq_local) == 0:
                continue
            q_cts = [str(all_ct[qi[li]]) for li in rq_local]
            if raw_m == "cellfishing" and cellfishing_dir is not None:
                idx_p = cellfishing_dir / f"pan_s{si + 1}_idx.tsv"
                sim_p = cellfishing_dir / f"pan_s{si + 1}_sim.tsv"
                if not (idx_p.is_file() and sim_p.is_file()):
                    continue
                I50 = pd.read_csv(idx_p, sep="\t").iloc[:, 1:51].to_numpy(dtype=np.int32)
                D50 = pd.read_csv(sim_p, sep="\t").iloc[:, 1:51].to_numpy(dtype=np.float64)
            else:
                ep = find_embedding(emb_dir, raw_m, si + 1)
                if ep is None:
                    continue
                emb = np.load(ep)
                D50, I50 = faiss_cosine_search(emb[sm["rmask"]], emb[qi[rq_local]], 50)

            fixed_nbrs = [I50[j, :50] for j in range(len(rq_local))]
            adapt_nbrs, adapt_info = [], []
            for j in range(len(rq_local)):
                res = local_window_boundary(D50[j, :50], width=10)
                keep = int(len(D50[j, :50]) - res["n_below_threshold"]) if res["status"] == "found" else 50
                res["keep"] = keep
                adapt_nbrs.append(I50[j, :keep])
                adapt_info.append(res)

            sc_fix = batch_welch_variable_k(fixed_nbrs, sm["Xr"], sm["Xr_sq"], sm["rm"], sm["rv"], sm["n_ref"], gt_idx_map, q_cts)
            sc_adp = batch_welch_variable_k(adapt_nbrs, sm["Xr"], sm["Xr_sq"], sm["rm"], sm["rv"], sm["n_ref"], gt_idx_map, q_cts)
            plat_scores["Fixed Top50"].append((float(np.mean([x[0] for x in sc_fix])), float(np.mean([x[1] for x in sc_fix])), float(np.mean([x[2] for x in sc_fix]))))
            plat_scores["Adaptive"].append((float(np.mean([x[0] for x in sc_adp])), float(np.mean([x[1] for x in sc_adp])), float(np.mean([x[2] for x in sc_adp]))))

            if raw_m == "scimilarity":
                ref_ct = sm["ref_ct"]
                vc_ref = pd.Series(ref_ct).value_counts()
                target_specs = {1: ("b", "mast", "gain"), 3: ("c", "macrophage", "gain"), 2: ("d", "mast", "zero")}
                if si in target_specs:
                    pid, want_ct, mode = target_specs[si]
                    cands = [
                        (j, int(np.sum(ref_ct[I50[j, :50]] == want_ct)), int(adapt_info[j]["keep"]),
                         int(np.sum(ref_ct[I50[j, : int(adapt_info[j]["keep"])]] == want_ct)), sc_fix[j][0], sc_adp[j][0])
                        for j in range(len(rq_local)) if q_cts[j] == want_ct
                    ]
                    if cands:
                        bj, same50, keep, same_ad, rec50, rec_ad = (
                            max(cands, key=lambda x: (x[5] - x[4], x[3] / max(x[2], 1)))
                            if mode == "gain"
                            else min(cands, key=lambda x: (x[1], x[5]))
                        )
                        info = adapt_info[bj]
                        rcnt = int(vc_ref.get(want_ct, 0))
                        for rk in range(50):
                            example_rows.append({
                                "panel": pid, "platform": sm["tech"], "celltype": want_ct, "query_idx": int(qi[rq_local[bj]]),
                                "ref_count": rcnt, "ref_total": sm["n_ref"], "rank": rk + 1,
                                "similarity": round(float(D50[bj, rk]), 6), "same_type": int(ref_ct[I50[bj, rk]] == want_ct),
                                "retained_adaptive": int((rk + 1) <= keep), "adaptive_keep": keep,
                                "knee_rank": int(info["knee_rank"]) if np.isfinite(info["knee_rank"]) else 50,
                                "left_mean": round(float(info.get("left_mean", np.nan)), 6),
                                "right_mean": round(float(info.get("right_mean", np.nan)), 6),
                                "fixed_same": same50, "adaptive_same": same_ad,
                                "fixed_recall": round(float(rec50), 6), "adaptive_recall": round(float(rec_ad), 6),
                            })

        for mode in ("Fixed Top50", "Adaptive"):
            vals = plat_scores[mode]
            if vals:
                rare_summary_rows.append({
                    "method": disp_m, "mode": mode,
                    "recall": round(float(np.mean([x[0] for x in vals])), 6),
                    "precision": round(float(np.mean([x[1] for x in vals])), 6),
                    "f1": round(float(np.mean([x[2] for x in vals])), 6),
                    "n_rare_queries": total_rare,
                })

    pd.DataFrame(example_rows).to_csv(output_dir / "supp_s16bcd_examples.csv", index=False)
    pd.DataFrame(rare_summary_rows).to_csv(output_dir / "supp_s16efg_rare_summary.csv", index=False)

    # S17: Fixed K vs Adaptive-1000 on 6 common Pancreas cell types (747 sampled common queries)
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
            max_k = min(2000, sm["n_ref"])
            D, I = faiss_cosine_search(emb[sm["rmask"]], emb[sm["qi"][sm["comm_local"]]], max_k)
            q_cts = [str(all_ct[sm["qi"][li]]) for li in sm["comm_local"]]

            adp_nbrs = []
            for j in range(len(q_cts)):
                res = local_window_boundary(D[j, :1000], width=10)
                keep = int(1000 - res["n_below_threshold"]) if res["status"] == "found" else 1000
                adp_nbrs.append(I[j, :keep])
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
    print(f"Wrote S16a-g & S17a-l tables -> {output_dir}")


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Supplementary Figures S15-S19 source data.")
    parser.add_argument("--tasks", choices=["all", "s15", "s16_s17", "s18_s19"], default="all")
    parser.add_argument("--pbmc-h5ad", type=Path, help="PBMC-Ding AnnData (.h5ad)")
    parser.add_argument("--pbmc-splits-dir", type=Path, help="Directory with PBMC split_{1..9}_query_index_method.npy")
    parser.add_argument("--pbmc-emb-dir", type=Path, help="Directory with PBMC model embeddings")
    parser.add_argument("--pbmc-pred-deg-dir", type=Path, help="PBMC predicted_deg directory")
    parser.add_argument("--pbmc-marker-dir", type=Path, help="PBMC marker_annotations directory")
    parser.add_argument("--pancreas-h5ad", type=Path, help="Pancreas AnnData (.h5ad)")
    parser.add_argument("--pancreas-splits-dir", type=Path, help="Directory with Pancreas split_{1..4}_query_index_method.npy")
    parser.add_argument("--pancreas-emb-dir", type=Path, help="Directory with Pancreas model embeddings")
    parser.add_argument("--cellmarker-xlsx", type=Path, help="CellMarker 2.0 Human Excel file")
    parser.add_argument("--cellfishing-dir", type=Path, default=None, help="Optional dir with pan_s{1..4}_{idx,sim}.tsv from CellFishing.jl")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for Supp CSVs")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.tasks in ("all", "s15"):
        req = (args.pbmc_h5ad, args.pbmc_splits_dir, args.pbmc_emb_dir, args.pbmc_marker_dir,
               args.pancreas_h5ad, args.pancreas_splits_dir, args.pancreas_emb_dir, args.cellmarker_xlsx)
        if not all(req):
            raise SystemExit("s15 requires PBMC + Pancreas h5ad, splits, embeddings, and marker annotations")
        aggregate_s15(*req, args.output_dir)

    if args.tasks in ("all", "s16_s17"):
        req = (args.pancreas_h5ad, args.pancreas_splits_dir, args.pancreas_emb_dir, args.cellmarker_xlsx)
        if not all(req):
            raise SystemExit("s16_s17 requires --pancreas-h5ad, --pancreas-splits-dir, --pancreas-emb-dir, --cellmarker-xlsx")
        aggregate_s16_s17(*req, args.output_dir, cellfishing_dir=args.cellfishing_dir)

    if args.tasks in ("all", "s18_s19"):
        req = (args.pbmc_h5ad, args.pbmc_pred_deg_dir, args.pbmc_marker_dir)
        if not all(req):
            raise SystemExit("s18_s19 requires --pbmc-h5ad, --pbmc-pred-deg-dir, --pbmc-marker-dir")
        aggregate_s18_s19(*req, args.output_dir)


if __name__ == "__main__":
    main()
