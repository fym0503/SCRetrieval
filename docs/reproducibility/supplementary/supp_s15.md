# Supplementary Figure S15: Marker Recovery with Limited Query Numbers or Diversity

Comparison of **Fixed Top-50 reference retrieval** against **query-pool Leiden clustering** (`resolution = 1.0`, `seed = 0`, `k = min(15, N - 1)` Euclidean kNN on L2-normalized embeddings) across 11 embedding models on **PBMC-Ding** and **Pancreas**, split into two independent subpanel scripts:
- **Panels a–f (`supp_s15af_query_size.py`)**: Query pool sizes $N \in \{5, 10, 20, 50, 100, 200\}$.
- **Panels g–l (`supp_s15gl_celltype_div.py`)**: 200-cell query pools containing $1\text{–}4$ cell types.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s15af_query_size.png
:alt: Supplementary Figure 15a-f: Marker recovery across query pool sizes N = 5-200
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 15a–f: Marker recovery across limited query pool sizes (N = 5–200) on PBMC-Ding and Pancreas.
```

```{figure} ../../_static/reproduced/supp/supp_s15gl_celltype_div.png
:alt: Supplementary Figure 15g-l: Marker recovery across 1-4 cell types in 200-cell query pools
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 15g–l: Marker recovery across limited cell-type diversity (1–4 cell types, N = 200) on PBMC-Ding and Pancreas.
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot Per-Panel from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s15af_query_size.py   --out results/figures/supp/supp_s15af_query_size.pdf
python scripts/figures/supp/supp_s15gl_celltype_div.py --out results/figures/supp/supp_s15gl_celltype_div.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Recompute supp_s15_query_size.csv and supp_s15_celltype_div.csv directly from
# PBMC-Ding.h5ad (9 splits), pancreas.h5ad (4 splits), 11 embeddings, and igraph/leidenalg:
python scripts/aggregation/aggregate_supp_s15_limited_query.py \
    --pbmc-h5ad data/PBMC-Ding/PBMC-Ding.h5ad \
    --pbmc-splits-dir data/PBMC-Ding \
    --pbmc-emb-dir embeddings/PBMC-Ding \
    --pbmc-marker-dir results/deg/marker_annotations \
    --pancreas-h5ad data/Pancreas/pancreas.h5ad \
    --pancreas-splits-dir data/Pancreas \
    --pancreas-emb-dir embeddings/Pancreas \
    --cellmarker-xlsx data/annotations/Cell_marker_Human.xlsx \
    --output-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s15_query_size.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s15_query_size.csv
:language: text
:lines: 1-10
```

**`results/source_data/supp/supp_s15_celltype_div.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s15_celltype_div.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Per-Panel Plotting)

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_supp_s15_limited_query.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s15_limited_query.py
:language: python
:linenos:
```
:::

:::{dropdown} Panels a–f plotting script (`scripts/figures/supp/supp_s15af_query_size.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s15af_query_size.py
:language: python
:linenos:
```
:::

:::{dropdown} Panels g–l plotting script (`scripts/figures/supp/supp_s15gl_celltype_div.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s15gl_celltype_div.py
:language: python
:linenos:
```
:::
