# Supplementary Figures S30–S31: 5-Metric Abundance Analysis (R2 Post-Fix)

Per-cell-type abundance correlations (S30) and Rare/Medium/Abundant FM vs. TM comparisons (S31) across MAP, VoteAcc, AvgAcc, R1-corrected nDCG, and MRR using R2 post-fix outputs.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s30_abundance_5metrics_corr.png
:alt: Supplementary Figure 30: Cell-Type Abundance vs. 5 Accuracy Metrics (R2 Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 30: Cell-Type Abundance vs. 5 Accuracy Metrics (R2 Post-Fix)
```
```{figure} ../../_static/reproduced/supp/supp_s31_abundance_5metrics_tertiles.png
:alt: Supplementary Figure 31: FM vs. TM Across Abundance Tertiles (R2 Post-Fix + R1 nDCG)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 31: FM vs. TM Across Abundance Tertiles (R2 Post-Fix + R1 nDCG)
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot Per-Figure from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s30_abundance_corr.py     --out results/figures/supp/supp_s30_abundance_5metrics_corr.pdf
python scripts/figures/supp/supp_s31_abundance_tertiles.py --out results/figures/supp/supp_s31_abundance_5metrics_tertiles.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Re-aggregate supp_s30_abundance_5metrics_corr.csv and supp_s31_abundance_5metrics_tertiles.csv
# from per-cell-type 5-metric retrieval outputs (all_celltype_metrics_postfix.csv):
python scripts/aggregation/aggregate_fig5_rarity.py \
    --celltype-metrics results/source_data/supp/all_celltype_metrics_postfix.csv \
    --fig5-out-dir results/source_data/fig5 \
    --supp-out-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s31_abundance_5metrics_tertiles.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s31_abundance_5metrics_tertiles.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Per-Figure Plotting)

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_fig5_rarity.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_fig5_rarity.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S30 plotting script (`scripts/figures/supp/supp_s30_abundance_corr.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s30_abundance_corr.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S31 plotting script (`scripts/figures/supp/supp_s31_abundance_tertiles.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s31_abundance_tertiles.py
:language: python
:linenos:
```
:::
