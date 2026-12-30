import time
import warnings
import anndata
import Cell_BLAST as cb
import scanpy as sc
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
warnings.simplefilter("ignore")
cb.config.RANDOM_SEED = 0
def parse_args():
    parse = argparse.ArgumentParser(description='Cell Embedding Retrieval from data')
    parse.add_argument('--input_adata', default=None, type=str, required=True, help='Input reference/single .h5ad path')
    parse.add_argument('--output_adata', default=None, type=str, required=True, help='Output reference/single .npy path')
    parse.add_argument('--output_pair_adata', default=None, type=str, help='Output paired query .npy path')
    parse.add_argument('--paired_adata', default=None, type=str, help='Optional paired query .h5ad path')
    parse.add_argument('--query_index', default=None, type=str, help='Optional .npy query indices excluded during LOPO training')
    parse.add_argument('--use_raw_counts', action='store_true', help='Use .raw.X counts if .X is non-integer')
    return parse.parse_args()


def _maybe_raw_counts(ad):
    x_sample = ad.X[:min(50, ad.n_obs)]
    if hasattr(x_sample, "toarray"):
        x_sample = x_sample.toarray()
    if not np.allclose(x_sample, np.round(x_sample)) and ad.raw is not None:
        if ad.var_names.isin(ad.raw.var_names).all():
            ad = ad.copy()
            ad.X = ad.raw[:, ad.var_names].X.copy()
    return ad


def _get_gene_names(ad):
    if "feature_name" in ad.var.columns:
        return [str(i) for i in ad.var["feature_name"]]
    return [str(i) for i in ad.var_names]


def _collapse_duplicate_genes(ad):
    temp_df = ad.to_df()
    temp_df.columns = list(temp_df.columns)
    temp_df = temp_df.groupby(by=temp_df.columns, axis=1).sum()
    out = sc.AnnData(temp_df)
    out.obs_names = temp_df.index
    out.var_names = temp_df.columns
    return out


args = parse_args()

adata = anndata.read_h5ad(args.input_adata)
if args.use_raw_counts:
    adata = _maybe_raw_counts(adata)
adata.var_names = _get_gene_names(adata)

paired_adata = None
if args.paired_adata is not None:
    paired_adata = anndata.read_h5ad(args.paired_adata)
    if args.use_raw_counts:
        paired_adata = _maybe_raw_counts(paired_adata)
    paired_adata.var_names = _get_gene_names(paired_adata)
    if len(set(adata.var_names) & set(paired_adata.var_names)) < len(
        set(i.upper() for i in adata.var_names) & set(i.upper() for i in paired_adata.var_names)
    ):
        paired_adata.var_names = [i.upper() for i in paired_adata.var_names]
        adata.var_names = [i.upper() for i in adata.var_names]

adata = _collapse_duplicate_genes(adata)
if paired_adata is not None:
    paired_adata = _collapse_duplicate_genes(paired_adata)
    shared_genes = adata.var_names.intersection(paired_adata.var_names)
    if len(shared_genes) == 0:
        raise ValueError("No overlapping genes found between input_adata and paired_adata.")
    adata = adata[:, shared_genes].copy()
    paired_adata = paired_adata[:, shared_genes].copy()
if args.query_index is not None:
    query_indexes = np.load(args.query_index)
    mask = np.ones(adata.n_obs, dtype=bool)
    mask[query_indexes] = False
    train_adata = adata[mask].copy()
else:
    train_adata = adata

model = cb.directi.fit_DIRECTi(
    train_adata,
    latent_dim=10, cat_dim=20, epoch=20, learning_rate=0.001
)
adata.obsm["X_latent"] = model.inference(adata)
os.makedirs(os.path.dirname(os.path.abspath(args.output_adata)), exist_ok=True)
np.save(args.output_adata, adata.obsm["X_latent"])

if paired_adata is not None and args.output_pair_adata is not None:
    paired_adata.obsm["X_latent"] = model.inference(paired_adata)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_pair_adata)), exist_ok=True)
    np.save(args.output_pair_adata, paired_adata.obsm["X_latent"])
