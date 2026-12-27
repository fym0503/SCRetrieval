"""Shared helpers for marker-recovery aggregation scripts (S15-S21).

Implements both the exact R1 Scanpy Wilcoxon rank-sum DEG engine (``normalize_total(None)``
+ ``log1p`` + tie-corrected Wilcoxon + BH-FDR < 0.05 + Top-100 positive genes, matching
``Manuscript Figure 3`` and ``Supplementary Figures S15-S21``) and an optional fast
Welch's t-test approximation, plus robust paired/multi-split embedding and CellFishing.jl
neighbor-TSV loaders (supporting both integer row indices and string cell barcodes).
"""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm, rankdata

MODELS_11 = [
    ("cellplm", "CellPLM"), ("scmulan", "scMuLan"), ("geneformer", "Geneformer"),
    ("scgpt", "scGPT"), ("scimilarity", "SCimilarity"), ("uce", "UCE"),
    ("scfoundation", "scFoundation"), ("scvi", "scVI"), ("linearscvi", "LDVAE"),
    ("pca", "PCA"), ("cellblast", "CellBlast"),
]
MODELS_12_PBMC = [
    ("uce", "UCE"), ("scimilarity", "SCimilarity"), ("cellfishing", "CellFishing.jl"),
    ("scMulan", "scMuLan"), ("scfoundation", "scFoundation"), ("geneformer", "Geneformer"),
    ("cellblast", "CellBlast"), ("scgpt", "scGPT"), ("cellplm", "CellPLM"),
    ("linearscvi", "LDVAE"), ("scvi", "scVI"), ("pca", "PCA"),
]
FM_SET = {"SCimilarity", "scFoundation", "UCE", "scGPT", "scMuLan", "CellPLM", "Geneformer"}


def load_pbmc_markers(marker_dir: Path) -> dict[str, set[str]]:
    gt: dict[str, set[str]] = {}
    for p in sorted(marker_dir.glob("* marker.csv")):
        ct = p.name[: -len(" marker.csv")]
        ct = "Natural killer cell" if ct == "Nature killer cell" else ct
        gt[ct] = set(pd.read_csv(p, sep="\t").iloc[:, 2].dropna().astype(str).str.upper().str.strip())
    return gt


def load_cellmarker_map(xlsx_path: Path, alias_map: dict[str, list[str]]) -> dict[str, set[str]]:
    cm = pd.read_excel(xlsx_path)
    cm["cnl"] = cm["cell_name"].astype(str).str.lower().str.strip()
    cm["sym"] = cm["Symbol"].astype(str).str.upper().str.strip()
    by_norm = cm[cm["cell_type"] == "Normal cell"].groupby("cnl")["sym"].apply(set).to_dict()
    by_all = cm.groupby("cnl")["sym"].apply(set).to_dict()
    out: dict[str, set[str]] = {}
    for ct, aliases in alias_map.items():
        gs = set().union(*(by_norm.get(a, set()) for a in aliases))
        if len(gs) < 5:
            gs |= set().union(*(by_all.get(a, set()) for a in aliases))
        if len(gs) >= 5:
            out[ct] = gs
    return out


def load_pancreas_markers(cellmarker_xlsx: Path) -> dict[str, set[str]]:
    return load_cellmarker_map(cellmarker_xlsx, {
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
    })


def prep_norm_expr(
    adata: ad.AnnData,
    gene_col: str | None = None,
    target_sum: float | None = None,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Normalize expression matrix matching Scanpy ``normalize_total(target_sum)`` + ``log1p``.

    When ``target_sum=None`` (default), normalizes each cell to the median total count across
    cells (exact Scanpy default used in R1 DEG marker recovery).
    """
    syms = (
        adata.var[gene_col].astype(str).str.upper().str.strip().to_numpy()
        if (gene_col and gene_col in adata.var.columns)
        else adata.var_names.astype(str).str.upper().str.strip().to_numpy()
    )
    uidx = np.sort(np.unique(syms, return_index=True)[1])
    X = adata.raw.X if adata.raw is not None else adata.X
    X = (X.tocsr() if sp.issparse(X) else sp.csr_matrix(X))[:, uidx].tocsr().astype(np.float32)
    xs = X[: min(50, X.shape[0])].toarray()
    if np.allclose(xs, np.round(xs)) and float(xs.max()) > 20.0:
        rs = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
        nz = rs[rs > 0]
        tgt = float(np.median(nz)) if (target_sum is None and len(nz)) else float(target_sum or 1e4)
        inv = np.where(rs > 0, tgt / np.maximum(rs, 1e-8), 0.0).astype(np.float32)
        X = (sp.diags(inv) @ X).tocsr()
        X.data = np.log1p(X.data)
    return X, syms[uidx]


def find_embedding(emb_dir: Path, raw_m: str, split_i: int, role: str | None = None) -> Path | None:
    """Locate a model embedding ``.npy`` across both multi-split and paired directory layouts."""
    if not emb_dir.is_dir():
        return None
    m_low = raw_m.lower()
    aliases = {m_low}
    if m_low == "linearscvi":
        aliases.add("ldvae")
    elif m_low == "scmulan":
        aliases.add("scmulan")

    all_npy = sorted(emb_dir.rglob("*.npy"))
    # 1. Exact standard multi-split patterns
    for a in aliases:
        t1, t2 = f"embeds_{a}.npy", f"/{a}/method_{split_i}.npy"
        for p in all_npy:
            pl = p.as_posix().lower()
            if p.name.lower() == t1 or t2 in pl:
                return p
    # 2. Paired layouts: {prefix}_{role}_{model}.npy or {model}/{role}_embeds.npy or {role}_{model}.npy
    if role:
        r_low = role.lower()
        for a in aliases:
            for p in all_npy:
                nm = p.name.lower()
                pl = p.as_posix().lower()
                if (
                    nm == f"{r_low}_embeds.npy" and f"/{a}/" in pl
                ) or (
                    nm.endswith(f"_{r_low}_{a}.npy")
                ) or (
                    nm == f"{r_low}_{a}.npy"
                ) or (
                    nm == f"{a}_{r_low}.npy"
                ):
                    return p
    # 3. Single-file model fallback inside a role-scoped directory
    for a in aliases:
        for p in all_npy:
            if p.stem.lower() == a or p.name.lower().endswith(f"_{a}.npy"):
                return p
    return None


def load_cellfishing_neighbors(
    tsv_path: Path,
    ref_barcodes: np.ndarray | list[str] | None = None,
    k: int = 50,
    query_barcodes: np.ndarray | list[str] | None = None,
) -> np.ndarray:
    """Load a CellFishing.jl neighbor TSV handling both integer row indices and string barcodes."""
    df = pd.read_csv(tsv_path, sep="\t", dtype=str)
    # Align rows by query_barcodes if column 0 contains query IDs matching query_barcodes
    if query_barcodes is not None and len(df) != len(query_barcodes):
        q_map = {str(v): i for i, v in enumerate(df.iloc[:, 0].astype(str))}
        if all(str(qb) in q_map for qb in query_barcodes):
            df = df.iloc[[q_map[str(qb)] for qb in query_barcodes]].reset_index(drop=True)
    nbr_cols = df.iloc[:, 1 : 1 + k]
    # Fast path: pure integer indices
    try:
        arr = nbr_cols.to_numpy(dtype=np.int64)
        # Convert 1-based Julia indices if max == len(ref_barcodes) and min >= 1
        if ref_barcodes is not None and arr.min() >= 1 and arr.max() == len(ref_barcodes):
            arr = arr - 1
        return arr.astype(np.int32)
    except (ValueError, TypeError):
        pass
    if ref_barcodes is None:
        raise ValueError(f"{tsv_path} contains non-integer barcodes; ref_barcodes is required.")
    bc_to_idx = {str(b): i for i, b in enumerate(ref_barcodes)}
    out = np.empty((len(nbr_cols), nbr_cols.shape[1]), dtype=np.int32)
    vals = nbr_cols.to_numpy(dtype=str)
    for r in range(vals.shape[0]):
        for c in range(vals.shape[1]):
            cell = vals[r, c]
            if cell in bc_to_idx:
                out[r, c] = bc_to_idx[cell]
            else:
                raise KeyError(f"Reference barcode {cell!r} from {tsv_path.name} not found in reference AnnData.")
    return out


def faiss_cosine_search(ref_emb: np.ndarray, qry_emb: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    import faiss

    re = np.ascontiguousarray(ref_emb, dtype=np.float32)
    qe = np.ascontiguousarray(qry_emb, dtype=np.float32)
    faiss.normalize_L2(re)
    faiss.normalize_L2(qe)
    index = faiss.IndexFlatIP(re.shape[1])
    index.add(re)
    return index.search(qe, k)


def _benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    adj = ranked * (n / np.arange(1, n + 1, dtype=np.float64))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(n, dtype=np.float64)
    out[order] = adj
    return out


def precompute_wilcoxon_ranks(X_ref: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """Precompute per-gene dense ranks and Scanpy tie-correction terms across all reference cells."""
    X_csc = X_ref.tocsc()
    n_obs, n_vars = X_csc.shape
    ranks = np.empty((n_obs, n_vars), dtype=np.float32)
    tie_corr = np.ones(n_vars, dtype=np.float64)
    denom = float(n_obs) * (float(n_obs) * float(n_obs) - 1.0)
    for g in range(n_vars):
        col = X_csc.getcol(g).toarray().ravel()
        r = rankdata(col, method="average")
        ranks[:, g] = r.astype(np.float32)
        _, counts = np.unique(col, return_counts=True)
        ties = counts[counts > 1].astype(np.float64)
        if len(ties):
            tie_corr[g] = max(1.0 - float(np.sum(ties**3 - ties)) / denom, 0.0)
    return ranks, tie_corr


def batch_wilcoxon_variable_k(
    nbr_lists: list[np.ndarray],
    ranks: np.ndarray,
    tie_corr: np.ndarray,
    gt_idx_map: dict[str, np.ndarray],
    cts: list[str],
    top_n: int = 100,
    fdr_thresh: float = 0.05,
) -> list[tuple[float, float, float]]:
    """Exact Scanpy tie-corrected Wilcoxon rank-sum + BH-FDR < 0.05 Top-N marker scorer."""
    n_ref, n_vars = ranks.shape
    out: list[tuple[float, float, float]] = []
    for nb, ct in zip(nbr_lists, cts):
        gt_idx = gt_idx_map.get(ct)
        if gt_idx is None or len(nb) == 0:
            out.append((0.0, 0.0, 0.0))
            continue
        nb_uniq = np.unique(np.asarray(nb, dtype=np.int64))
        n1 = len(nb_uniq)
        n2 = n_ref - n1
        if n1 == 0 or n2 <= 0:
            out.append((0.0, 0.0, 0.0))
            continue
        rsum = ranks[nb_uniq].sum(axis=0, dtype=np.float64)
        mean_r = n1 * (n_ref + 1.0) / 2.0
        std_r = np.sqrt(tie_corr * (n1 * n2 * (n_ref + 1.0) / 12.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(std_r > 0.0, (rsum - mean_r) / std_r, 0.0)
        pvals = 2.0 * norm.sf(np.abs(z))
        padj = _benjamini_hochberg(pvals)
        sig = np.where((padj < fdr_thresh) & (z > 0.0))[0]
        if len(sig) == 0:
            out.append((0.0, 0.0, 0.0))
            continue
        sig_sorted = sig[np.argsort(-z[sig])][:top_n]
        hit = int(np.isin(sig_sorted, gt_idx).sum())
        rec = hit / float(len(gt_idx))
        prec = hit / float(top_n)
        f1 = (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0.0 else 0.0
        out.append((rec, prec, f1))
    return out


def batch_welch_top100(
    sum1: np.ndarray, sq1: np.ndarray, n1: np.ndarray,
    bg_mean: np.ndarray, bg_var: np.ndarray, n_bg: int,
    gt_idx_map: dict[str, np.ndarray], cts: list[str],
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
        rec, prec = hit / float(len(gt_idx)), hit / 100.0
        out.append((rec, prec, (2.0 * rec * prec / (rec + prec)) if (rec + prec) > 0 else 0.0))
    return out


def batch_welch_variable_k(
    nbr_lists: list[np.ndarray], Xr: sp.csr_matrix, Xr_sq: sp.csr_matrix,
    rm: np.ndarray, rv: np.ndarray, n_ref: int,
    gt_idx_map: dict[str, np.ndarray], cts: list[str],
) -> list[tuple[float, float, float]]:
    B = len(nbr_lists)
    if B == 0:
        return []
    rows = np.concatenate([np.full(len(nb), i, dtype=np.int32) for i, nb in enumerate(nbr_lists)])
    cols = np.concatenate([np.asarray(nb, dtype=np.int32) for nb in nbr_lists])
    ks = np.array([max(len(nb), 1) for nb in nbr_lists], dtype=np.float32)
    S = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(B, n_ref))
    return batch_welch_top100((S @ Xr).toarray(), (S @ Xr_sq).toarray(), ks, rm, rv, n_ref, gt_idx_map, cts)
