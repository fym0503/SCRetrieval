# Supplementary Figure S23: Top-K Sensitivity for Novel Cell State Detection

Hyperparameter sensitivity of Top-$K$ ($K \in \{1, 2, 3, 4, 5, 10, 20, 30\}$) similarity-based AUROC across all 12 methods on PBMC-Ding (all 9 immune cell types), Pancreas (13 cell types), Ionocyte (4 directions), and COVID-19 (5 subpopulations), with `CellFishing.jl` distance-to-similarity inversion (`1 / mean_distance`).

> **Note on PBMC neighbor cap:** For PBMC-Ding, the 11 non-CellFishing methods stored up to 10 nearest-neighbor columns in the original similarity archives, so $K=20$ and $K=30$ reuse the same Top-10 neighbors for those 11 methods (whereas `CellFishing.jl` evaluates up to $K=30$).

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s23_novel_topk_auroc.png
:alt: Supplementary Figure 23: Top-K AUROC sensitivity for novel cell state detection
:align: center
:width: 92%
:figclass: repro-fig

Supplementary Figure 23: Top-K (K = 1..30) AUROC curves across PBMC-Ding, Pancreas, Ionocyte, and COVID-19.
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s23_novel_topk_auroc.py \
  --out results/figures/supp/supp_s23_novel_topk_auroc.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Recompute S23, S27, and S29 tables directly from per-experiment .npz score archives:
python scripts/aggregation/aggregate_supp_s23_s29_novel.py \
  --novel-data-dir /path/to/data/novel \
  --output-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s23_novel_topk_auroc.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s23_novel_topk_auroc.csv
:language: text
:lines: 1-12
```

---

## Source Code

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_supp_s23_s29_novel.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s23_s29_novel.py
:language: python
:linenos:
```
:::

:::{dropdown} Plotting script (`scripts/figures/supp/supp_s23_novel_topk_auroc.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s23_novel_topk_auroc.py
:language: python
:linenos:
```
:::
