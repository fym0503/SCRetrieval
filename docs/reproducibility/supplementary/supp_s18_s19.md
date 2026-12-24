# Supplementary Figures S18–S19: PBMC Marker Recovery Across Top-K Genes (K = 100–300)

Quantitative marker-gene recovery on **PBMC-Ding** across $K \in \{100, 150, 200, 250, 300\}$ top differential genes from Top-50 retrieved neighborhoods (**1,797 marker-eligible queries** across 9 sequencing platforms, 12 retrieval methods + random-gene baseline):

- **Supplementary Figure 18**: Mean Top-$K$ ground-truth marker recall curves (panel **a**) and ranked 9-platform recall violins for $K = 150, 200, 250, 300$ (panel **b**).
- **Supplementary Figure 19**: Complementary Precision violins, F1 score violins, and pairwise Recall / Precision / F1 method-ranking Spearman correlation ($\rho$) heatmaps across the 12 retrieval methods for every $K \in \{100, 150, 200, 250, 300\}$.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s18_pbmc_topk_recall.png
:alt: Supplementary Figure 18: PBMC Top-K marker recall across K = 100 to 300
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 18: Quantitative evaluation of PBMC marker recall across K = 100 to 300 top differential genes.
```

```{figure} ../../_static/reproduced/supp/supp_s19_pbmc_precision_f1_corr.png
:alt: Supplementary Figure 19: PBMC marker Precision, F1, and pairwise metric Spearman correlations
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 19: Complementary Precision, F1 score, and method-ranking Spearman correlation matrices across K = 100 to 300 in PBMC-Ding.
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s18_s19_pbmc_topk_metrics.py \
    --out-dir results/figures/supp
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Re-aggregate supp_s18_s19_pbmc_topk_metrics.csv directly from raw predicted_deg/
# (12 methods x 9 PBMC platforms, 1,797 eligible queries) + PBMC-Ding.h5ad:
python scripts/aggregation/aggregate_supp_s15_s19_markers.py \
    --tasks s18_s19 \
    --pbmc-h5ad data/PBMC-Ding/PBMC-Ding.h5ad \
    --pbmc-pred-deg-dir results/deg/predicted_deg \
    --pbmc-marker-dir results/deg/marker_annotations \
    --output-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s18_s19_pbmc_topk_metrics.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s18_s19_pbmc_topk_metrics.csv
:language: text
:lines: 1-12
```

---

## Source Code (Data Generation & Plotting)

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_supp_s15_s19_markers.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s15_s19_markers.py
:language: python
:linenos:
```
:::

:::{dropdown} Standalone plotting script (`scripts/figures/supp/supp_s18_s19_pbmc_topk_metrics.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s18_s19_pbmc_topk_metrics.py
:language: python
:linenos:
```
:::
