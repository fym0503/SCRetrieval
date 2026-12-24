# Supplementary Figure S15: Marker Recovery with Limited Query Numbers or Diversity

Comparison of **Fixed Top-50 reference retrieval** against **query-pool Leiden clustering** (`resolution = 1.0`, `seed = 0`, `k = min(15, N - 1)` Euclidean kNN on L2-normalized embeddings) across 11 embedding models on **PBMC-Ding** and **Pancreas** under:
- **Limited query pool sizes** ($N \in \{5, 10, 20, 50, 100, 200\}$, panels **a–f**)
- **Limited cell-type diversity** ($1\text{–}4$ cell types in a 200-cell query pool, panels **g–l**)

All metrics (Recall, Precision, F1) are evaluated at the top 100 DEGs using matched evaluable queries.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s15_limited_query.png
:alt: Supplementary Figure 15: Marker recovery with limited query numbers or cell-type diversity
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 15: Marker recovery with limited query numbers or cell-type diversity across 11 embedding models on PBMC-Ding and Pancreas.
```

---

## How to Reproduce

```bash
python scripts/figures/supp/supp_s15_limited_query.py \
    --out results/figures/supp/supp_s15_limited_query.pdf
```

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

## Standalone Plotting Script

:::{dropdown} Expand full Python source code (`scripts/figures/supp/supp_s15_limited_query.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s15_limited_query.py
:language: python
:linenos:
```
:::
