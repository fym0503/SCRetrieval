import os
import argparse
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.decomposition import PCA


def _align_pair_genes(adata, pair_adata):
    """Align paired datasets on shared var_names or case-insensitive feature_name/var_names."""
    common_var = adata.var_names.intersection(pair_adata.var_names)
    best_a, best_b, best_n = None, None, len(common_var)

    candidates = [(pd.Index(adata.var_names.astype(str).str.upper()),
                   pd.Index(pair_adata.var_names.astype(str).str.upper()))]
    if "feature_name" in adata.var.columns and "feature_name" in pair_adata.var.columns:
        candidates.insert(0, (pd.Index(adata.var["feature_name"].astype(str).str.upper()),
                              pd.Index(pair_adata.var["feature_name"].astype(str).str.upper())))

    for keys_a, keys_b in candidates:
        pos_a = pd.Series(np.arange(adata.n_vars), index=keys_a)
        pos_a = pos_a[~pos_a.index.duplicated(keep="first")]
        pos_b = pd.Series(np.arange(pair_adata.n_vars), index=keys_b)
        pos_b = pos_b[~pos_b.index.duplicated(keep="first")]
        common_keys = pos_a.index.intersection(pos_b.index)
        if len(common_keys) > best_n:
            best_n = len(common_keys)
            best_a = pos_a.loc[common_keys].to_numpy()
            best_b = pos_b.loc[common_keys].to_numpy()

    if best_a is not None:
        adata = adata[:, best_a].copy()
        pair_adata = pair_adata[:, best_b].copy()
        pair_adata.var_names = adata.var_names.copy()
        return adata, pair_adata
    if len(common_var) > 0:
        return adata[:, common_var].copy(), pair_adata[:, common_var].copy()
    raise ValueError("No overlapping genes found between input_adata and paired_adata.")


def _maybe_lognorm(adata, auto_lognorm=True):
    """Apply library-size normalization + log1p if X appears to be raw integer counts."""
    if not auto_lognorm:
        return adata
    xs = adata.X[:min(50, adata.n_obs)]
    if hasattr(xs, "toarray"):
        xs = xs.toarray()
    if float(np.max(xs)) > 20.0 and np.allclose(xs, np.round(xs)):
        adata = adata.copy()
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
    return adata


def _to_dense_float32(X):
    if hasattr(X, "toarray"):
        return X.toarray().astype(np.float32, copy=False)
    return np.asarray(X, dtype=np.float32)


def parse_args():
    parse = argparse.ArgumentParser(description="PCA cell embedding extraction (paired or LOPO single-dataset).")
    parse.add_argument("--input_adata", required=True, type=str, help="Reference (or single-dataset) .h5ad path")
    parse.add_argument("--output_adata", required=True, type=str, help="Output .npy path for input_adata")
    parse.add_argument("--paired_adata", default=None, type=str, help="Optional paired query .h5ad path")
    parse.add_argument("--output_pair_adata", default=None, type=str, help="Output .npy path for paired_adata")
    parse.add_argument("--query_index", default=None, type=str, help="Optional .npy query indices for LOPO fit")
    parse.add_argument("--n_components", default=30, type=int, help="Number of principal components (default: 30)")
    parse.add_argument("--no_auto_lognorm", action="store_true", help="Disable automatic normalize_total+log1p when raw integer counts are detected")
    return parse.parse_args()


def main():
    args = parse_args()
    adata = _maybe_lognorm(sc.read_h5ad(args.input_adata), auto_lognorm=not args.no_auto_lognorm)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_adata)), exist_ok=True)

    if args.paired_adata is not None:
        paired_adata = _maybe_lognorm(sc.read_h5ad(args.paired_adata), auto_lognorm=not args.no_auto_lognorm)
        adata, paired_adata = _align_pair_genes(adata, paired_adata)
        X_ref = _to_dense_float32(adata.X)
        X_qry = _to_dense_float32(paired_adata.X)
        pca = PCA(n_components=args.n_components, svd_solver="arpack", random_state=0)
        pca.fit(X_ref)
        np.save(args.output_adata, pca.transform(X_ref).astype(np.float32))
        if args.output_pair_adata is not None:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_pair_adata)), exist_ok=True)
            np.save(args.output_pair_adata, pca.transform(X_qry).astype(np.float32))
    else:
        X_all = _to_dense_float32(adata.X)
        if args.query_index is not None:
            query_idx = np.load(args.query_index)
            mask = np.ones(adata.n_obs, dtype=bool)
            mask[query_idx] = False
            X_train = X_all[mask]
        else:
            X_train = X_all
        pca = PCA(n_components=args.n_components, svd_solver="arpack", random_state=0)
        pca.fit(X_train)
        np.save(args.output_adata, pca.transform(X_all).astype(np.float32))


if __name__ == "__main__":
    main()
