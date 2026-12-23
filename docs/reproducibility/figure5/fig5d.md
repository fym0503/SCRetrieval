# Figure 5d: sci-Plex3 Perturbation UMAP (SCimilarity)

UMAP projection of SCimilarity embeddings on the sci-Plex3 in vitro cell-line perturbation dataset (MCF7, K562, A549) colored by the top 10 drug conditions (or `--color-by pathway`).

## Input Data Requirement

:::{admonition} External Raw Archive Required
:class: note
Requires the multi-GB `sciplex3_pp_hvgenes_scFM_resplit.h5ad` and `sciplex3_scimilarity.npy` files from the benchmark data archive.
:::

---

## How to Reproduce

```bash
python scripts/figures/fig5/fig5d_sciplex_umap.py \
  --h5ad data/sciplex3_pp_hvgenes_scFM_resplit.h5ad \
  --embeddings data/sciplex3_scimilarity.npy \
  --out results/figures/fig5/fig5d_sciplex_umap.pdf
```

---

## Upstream Input Preparation

```bash
Download sciplex3_pp_hvgenes_scFM_resplit.h5ad and sciplex3_scimilarity.npy into data/ from the benchmark data archive.
```

---

## Standalone Plotting Script (`fig5d_sciplex_umap.py`)

:::{dropdown} Expand full Python source code (`scripts/figures/fig5/fig5d_sciplex_umap.py`)
```{literalinclude} ../../../scripts/figures/fig5/fig5d_sciplex_umap.py
:language: python
:linenos:
```
:::
