# Supplementary Figures S18–S19: PBMC Marker Recovery Across Top-K Genes (K = 100–300)

Quantitative marker-gene recovery on **PBMC-Ding** across $K \in \{100, 150, 200, 250, 300\}$ top differential genes (**1,797 marker-eligible queries** across 9 platforms, 12 methods + random baseline), split into four standalone per-panel scripts:

- **S18a (`supp_s18a_topk_curves.py`)**: Mean Top-$K$ ground-truth marker recall curves.
- **S18b (`supp_s18b_topk_violins.py`)**: Ranked 9-platform recall violins at $K = 150, 200, 250, 300$.
- **S19 Violins (`supp_s19_precision_f1_violins.py`)**: Precision and F1 score violins across $K = 100\text{–}300$.
- **S19 Heatmaps (`supp_s19_spearman_heatmaps.py`)**: Pairwise Recall / Precision / F1 Spearman $\rho$ matrices across the 12 retrieval methods.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s18a_topk_curves.png
:alt: Supplementary Figure 18a: Top-K marker recall curves across K = 100 to 300
:align: center
:width: 92%
:figclass: repro-fig

Supplementary Figure 18a: Top-K ground-truth marker recall curves across K = 100 to 300.
```

```{figure} ../../_static/reproduced/supp/supp_s18b_topk_violins.png
:alt: Supplementary Figure 18b: Ranked PBMC Top-K recall violins at K = 150 to 300
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 18b: Ranked 9-platform marker recall violins at K = 150, 200, 250, and 300.
```

```{figure} ../../_static/reproduced/supp/supp_s19_precision_f1_violins.png
:alt: Supplementary Figure 19: PBMC Precision and F1 violins across K = 100 to 300
:align: center
:width: 92%
:figclass: repro-fig

Supplementary Figure 19 (a,b,d,e,g,h,j,k,m,n): Complementary PBMC Precision and F1 score violins across K = 100–300.
```

```{figure} ../../_static/reproduced/supp/supp_s19_spearman_heatmaps.png
:alt: Supplementary Figure 19: Pairwise Recall/Precision/F1 Spearman correlation heatmaps
:align: center
:width: 98%
:figclass: repro-fig

Supplementary Figure 19 (c,f,i,l,o): Method-ranking Spearman correlation (ρ) heatmaps among Recall, Precision, and F1.
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot Per-Panel from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s18a_topk_curves.py        --out results/figures/supp/supp_s18a_topk_curves.pdf
python scripts/figures/supp/supp_s18b_topk_violins.py       --out results/figures/supp/supp_s18b_topk_violins.pdf
python scripts/figures/supp/supp_s19_precision_f1_violins.py --out results/figures/supp/supp_s19_precision_f1_violins.pdf
python scripts/figures/supp/supp_s19_spearman_heatmaps.py   --out results/figures/supp/supp_s19_spearman_heatmaps.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Re-aggregate supp_s18_s19_pbmc_topk_metrics.csv directly from raw predicted_deg/
# (12 methods x 9 PBMC platforms, 1,797 eligible queries) + PBMC-Ding.h5ad:
python scripts/aggregation/aggregate_supp_s18_s19_pbmc_topk.py \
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

## Source Code (Data Generation & Per-Panel Plotting)

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_supp_s18_s19_pbmc_topk.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s18_s19_pbmc_topk.py
:language: python
:linenos:
```
:::

:::{dropdown} Panel S18a plotting script (`scripts/figures/supp/supp_s18a_topk_curves.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s18a_topk_curves.py
:language: python
:linenos:
```
:::

:::{dropdown} Panel S18b plotting script (`scripts/figures/supp/supp_s18b_topk_violins.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s18b_topk_violins.py
:language: python
:linenos:
```
:::

:::{dropdown} Panel S19 Precision & F1 violins script (`scripts/figures/supp/supp_s19_precision_f1_violins.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s19_precision_f1_violins.py
:language: python
:linenos:
```
:::

:::{dropdown} Panel S19 Spearman heatmaps script (`scripts/figures/supp/supp_s19_spearman_heatmaps.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s19_spearman_heatmaps.py
:language: python
:linenos:
```
:::
