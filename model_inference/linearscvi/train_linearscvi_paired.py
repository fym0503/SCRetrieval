import scanpy as sc
import scvi
import os
import argparse
import tempfile
import pickle
import numpy as np
import pandas as pd


def _use_raw_counts_if_non_integer(ad):
    x_sample = ad.X[:min(50, ad.n_obs)]
    if hasattr(x_sample, "toarray"):
        x_sample = x_sample.toarray()
    if not np.allclose(x_sample, np.round(x_sample)) and ad.raw is not None:
        if ad.var_names.isin(ad.raw.var_names).all():
            ad = ad.copy()
            ad.X = ad.raw[:, ad.var_names].X.copy()
    return ad


def _align_pair_genes(adata, pair_adata):
    adata = _use_raw_counts_if_non_integer(adata)
    pair_adata = _use_raw_counts_if_non_integer(pair_adata)
    common_var = adata.var_names.intersection(pair_adata.var_names)
    best_a, best_b, best_n = None, None, len(common_var)

    # Check case-insensitive alignment on feature_name (if present) and var_names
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
        adata = adata[:, common_var].copy()
        pair_adata = pair_adata[:, common_var].copy()
        return adata, pair_adata
    raise ValueError("No overlapping genes found between input_adata and pair_adata.")


def parse_args():
    parse = argparse.ArgumentParser(description='scvi model training')  
    parse.add_argument('--input_adata', default=None, type=str, help='Input file path') 
    parse.add_argument('--query_index', default=None,  help='query index') 
    parse.add_argument('--output_data', default=None) 
    parse.add_argument('--output_dir', default=None) 
    parse.add_argument('--pair_adata', default=None) 
    parse.add_argument('--output_pair_data', default=None)
    args = parse.parse_args()
    return args

args = parse_args()
scvi.settings.seed = 0
sc.set_figure_params(figsize=(4, 4))
adata_path = args.input_adata
adata = sc.read(adata_path)
pair_adata_path = args.pair_adata

if pair_adata_path is not None:
    pair_adata = sc.read(pair_adata_path)
    adata, pair_adata = _align_pair_genes(adata, pair_adata)
else:
    pair_adata = None
    adata = _use_raw_counts_if_non_integer(adata)

if args.query_index is not None:
    query_indexes = np.load(args.query_index)
    mask = np.ones(len(adata), dtype=bool)
    mask[query_indexes] = False
    training_adata = adata[mask].copy()
else:
    print("no cell filtered")
    training_adata = adata.copy()

training_adata.layers['counts'] = training_adata.X.copy()
sc.pp.normalize_total(training_adata)
sc.pp.log1p(training_adata)
training_adata.raw = training_adata
scvi.model.LinearSCVI.setup_anndata(training_adata, layer="counts")
model = scvi.model.LinearSCVI(training_adata)
model.train()

adata.layers['counts'] = adata.X.copy()
sc.pp.normalize_total(adata)
sc.pp.log1p(adata)
adata.raw = adata

os.makedirs(os.path.dirname(os.path.abspath(args.output_data)), exist_ok=True)
npy_output = model.get_latent_representation(adata)
print("embedding was saved in {}".format(args.output_data))
np.save(args.output_data, npy_output)

if pair_adata is not None and args.output_pair_data is not None:
    pair_adata.layers['counts'] = pair_adata.X.copy()
    sc.pp.normalize_total(pair_adata)
    sc.pp.log1p(pair_adata)
    pair_adata.raw = pair_adata
    os.makedirs(os.path.dirname(os.path.abspath(args.output_pair_data)), exist_ok=True)
    npy_output = model.get_latent_representation(pair_adata)
    np.save(args.output_pair_data, npy_output)