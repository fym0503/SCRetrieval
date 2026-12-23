# Figure 6g: ADHC1 Spatial Similarity Map (Focused AD Atlas)

Spatial scatter map of `ADHC1` (`X5704ADHC`) colored by mean SCimilarity cosine similarity to healthy reference cells in the Focused AD Atlas, highlighting the low-similarity white-matter / pathology niche.

## Input Data Requirement

:::{admonition} External Raw Archive Required
:class: note
Requires the Focused AD Atlas spatial archive (`X5704ADHC.h5ad`, `combined_reference.h5ad`, and SCimilarity `.npy` embeddings) placed under `in_house_data/shared_data/`.
:::

---

## How to Reproduce

```bash
python scripts/figures/fig6/fig6g_spatial_sim_1m.py \
  --h5ad in_house_data/shared_data/X5704ADHC.h5ad \
  --ref-h5ad in_house_data/shared_data/combined_reference.h5ad \
  --index-csv in_house_data/shared_data/st_reference/scimilarity/index.csv \
  --query-emb in_house_data/shared_data/st_in_house_embedding/scimilarity/embeds.npy \
  --ref-emb in_house_data/shared_data/reference_embedding/scimilarity/embeds.npy \
  --out results/figures/fig6/fig6g_spatial_sim_1m.pdf
```

---

## Upstream Input Preparation

```bash
Alternatively pass a precomputed `--coords-csv` with columns `center_x,center_y,average_similarity`.
```

---

## Standalone Plotting Script (`fig6g_spatial_sim_1m.py`)

:::{dropdown} Expand full Python source code (`scripts/figures/fig6/fig6g_spatial_sim_1m.py`)
```{literalinclude} ../../../scripts/figures/fig6/fig6g_spatial_sim_1m.py
:language: python
:linenos:
```
:::
