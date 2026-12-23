# Figure 6j: ADHC1 Spatial Similarity Map (Integrated 100M Atlas)

Spatial scatter map of `ADHC1` (`X5704ADHC`) colored by mean SCimilarity similarity retrieved from the Integrated 100M Atlas.

## Input Data Requirement

:::{admonition} External Raw Archive Required
:class: note
Requires `X5704ADHC.h5ad` and `retrieval_output_50m.npy` from the 100M Atlas spatial archive placed under `in_house_data/shared_data/`.
:::

---

## How to Reproduce

```bash
python scripts/figures/fig6/fig6j_spatial_sim_100m.py \
  --h5ad in_house_data/shared_data/X5704ADHC.h5ad \
  --distances-npy in_house_data/shared_data/retrieval_output_50m.npy \
  --out results/figures/fig6/fig6j_spatial_sim_100m.pdf
```

---

## Upstream Input Preparation

```bash
Alternatively pass a precomputed `--coords-csv` with columns `center_x,center_y,distance`.
```

---

## Standalone Plotting Script (`fig6j_spatial_sim_100m.py`)

:::{dropdown} Expand full Python source code (`scripts/figures/fig6/fig6j_spatial_sim_100m.py`)
```{literalinclude} ../../../scripts/figures/fig6/fig6j_spatial_sim_100m.py
:language: python
:linenos:
```
:::
