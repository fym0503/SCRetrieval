#!/usr/bin/env python3
"""
Compute and cache the exact deterministic cosine UMAP coordinates and shared-gene UMI
distributions used in Revision Response Figure R3 (Major Comment #2 diagnostics):
  - Pancreas (6,321 cells): SCimilarity vs frozen Geneformer cosine UMAP
  - Arterial-RCA (6,000 scRNA-seq ref + 6,000 Slide-seq query subsample):
    reference-projected cosine UMAPs (scFoundation, PCA, LDVAE raw, scVI raw)
  - Arterial-RCA shared-gene raw UMI counts across all scRNA-seq cells & Slide-seq beads

Usage:
    python r2_benchmarks/figures/compute_major2_umaps.py \
        --data-dir data \
        --out-dir results/source_data/major2
"""
import argparse
import os
from pathlib import Path

import anndata as ad
import numpy as np
from sklearn.decomposition import PCA as SKPCA
from sklearn.preprocessing import normalize
import umap

REPO_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description="Compute UMAP & UMI caches for Response Figure R3.")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("SCRET_DATA_DIR", REPO_ROOT / "data")))
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("SCRET_MAJOR2_DIR", REPO_ROOT / "results/source_data/major2")))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pancreas UMAPs (SCimilarity vs frozen Geneformer)
    p = ad.read_h5ad(args.data_dir / "Pancreas/pancreas.h5ad")
    p_emb_dir = args.data_dir / "Pancreas/embeddings/Pancreas/embeddings"
    emb_scim = normalize(np.load(p_emb_dir / "embeds_scimilarity.npy").astype(np.float32))
    emb_gf = normalize(np.load(p_emb_dir / "embeds_geneformer.npy").astype(np.float32))

    u_p_scim = umap.UMAP(n_neighbors=30, min_dist=0.30, metric="cosine", random_state=42).fit_transform(emb_scim)
    u_p_gf = umap.UMAP(n_neighbors=30, min_dist=0.30, metric="cosine", random_state=42).fit_transform(emb_gf)

    np.savez_compressed(
        args.out_dir / "umap_cache.npz",
        p_ct=p.obs["celltype"].astype(str).values,
        p_tech=p.obs["tech"].astype(str).values,
        u_p_scim=u_p_scim,
        u_p_gf=u_p_gf,
    )

    # 2. Arterial-RCA shared-gene UMI counts & reference-projected cosine UMAPs
    sc = ad.read_h5ad(args.data_dir / "Arterial-RCA/right_coronary_artery_sc.h5ad")
    st = ad.read_h5ad(args.data_dir / "Arterial-RCA/right_coronary_artery_st.h5ad")
    sc_ct = sc.obs["cell_type"].astype(str).values
    st_ct = st.obs["cell_type"].astype(str).values

    shared = sc.raw.var_names.intersection(st.raw.var_names)
    np.savez_compressed(
        args.out_dir / "rca_shared_umi.npz",
        sc_ct=sc_ct,
        st_ct=st_ct,
        sc_umi=np.asarray(sc.raw[:, shared].X.sum(axis=1)).ravel(),
        st_umi=np.asarray(st.raw[:, shared].X.sum(axis=1)).ravel(),
    )

    rng = np.random.default_rng(42)
    idx_sc = np.sort(rng.choice(len(sc_ct), size=min(6000, len(sc_ct)), replace=False))
    idx_st = np.sort(rng.choice(len(st_ct), size=min(6000, len(st_ct)), replace=False))
    rca_emb_dir = args.data_dir / "Arterial-RCA/embeddings/Arterial-RCA"

    res = {}
    for m, dr in [("scfoundation", True), ("pca", False), ("linearscvi", False), ("scvi", False)]:
        a_sc = normalize(np.load(rca_emb_dir / f"right_coronary_artery_sc_{m}.npy")[idx_sc].astype(np.float32))
        a_st = normalize(np.load(rca_emb_dir / f"right_coronary_artery_st_{m}.npy")[idx_st].astype(np.float32))
        if dr and a_sc.shape[1] > 64:
            pca = SKPCA(n_components=50, random_state=42).fit(a_sc)
            a_sc = normalize(pca.transform(a_sc))
            a_st = normalize(pca.transform(a_st))
        model = umap.UMAP(n_neighbors=30, min_dist=0.30, metric="cosine", random_state=42)
        res[m] = (model.fit_transform(a_sc), model.transform(a_st))

    np.savez_compressed(
        args.out_dir / "umap_rca_refproj.npz",
        sc_ct=sc_ct[idx_sc],
        st_ct=st_ct[idx_st],
        scf_sc=res["scfoundation"][0], scf_st=res["scfoundation"][1],
        pca_sc=res["pca"][0], pca_st=res["pca"][1],
        ldvae_sc=res["linearscvi"][0], ldvae_st=res["linearscvi"][1],
        scvi_sc=res["scvi"][0], scvi_st=res["scvi"][1],
    )
    print(f"Saved UMAP & UMI caches to {args.out_dir}")


if __name__ == "__main__":
    main()
