"""Shared lightweight helpers for marker-recovery aggregation scripts (S15-S21)."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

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


def prep_norm_expr(adata: ad.AnnData, gene_col: str | None = None) -> tuple[sp.csr_matrix, np.ndarray]:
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
        rs = np.asarray(X.sum(axis=1)).ravel()
        inv = np.where(rs > 0, 1e4 / np.maximum(rs, 1e-8), 0.0).astype(np.float32)
        X = (sp.diags(inv) @ X).tocsr()
        X.data = np.log1p(X.data)
    return X, syms[uidx]


def find_embedding(emb_dir: Path, raw_m: str, split_i: int) -> Path | None:
    t1, t2 = f"embeds_{raw_m.lower()}.npy", f"/{raw_m.lower()}/method_{split_i}.npy"
    for p in emb_dir.rglob("*.npy"):
        if p.name.lower() == t1 or t2 in p.as_posix().lower():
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
