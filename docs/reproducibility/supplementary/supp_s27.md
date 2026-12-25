# Supplementary Figure S27: Fixed Similarity-Percentile Threshold Sensitivity (5%–30%)

Evaluation of F1 score, Recall, and Precision when classifying the lowest $X\%$ ($X \in \{5, 10, 15, 20, 25, 30\}$) similarity query cells as novel across COVID-19 (with corrected `Macro_c4-DNAJB1` labels), Pancreas, PBMC-Ding, and Ionocyte.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s27_novel_fixed_ratios.png
:alt: Supplementary Figure 27: Fixed similarity-percentile threshold sensitivity
:align: center
:width: 95%
:figclass: repro-fig

Supplementary Figure 27: F1 score, Recall, and Precision across 5%–30% fixed similarity-percentile cutoffs.
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s27_novel_fixed_ratios.py \
  --out results/figures/supp/supp_s27_novel_fixed_ratios.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
python scripts/aggregation/aggregate_supp_s23_s29_novel.py \
  --novel-data-dir /path/to/data/novel \
  --output-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s27_novel_fixed_ratios.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s27_novel_fixed_ratios.csv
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

:::{dropdown} Plotting script (`scripts/figures/supp/supp_s27_novel_fixed_ratios.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s27_novel_fixed_ratios.py
:language: python
:linenos:
```
:::
