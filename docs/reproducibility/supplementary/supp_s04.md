# Supplementary Figure S4: Correlations Among Accuracy Metrics (R2 Post-Fix)

Spearman rank correlations across all 12 methods among VoteAcc, AvgAcc, MAP, nDCG, MRR, and the Accuracy Composite across all 8 core benchmarks after R2 bug fixes.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s04_metric_correlations.png
:alt: Supplementary Figure 4: 5-Metric Spearman Correlations (R2 Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 4: 5-Metric Spearman Correlations (R2 Post-Fix)
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s04_metric_correlations.py \
    --out results/figures/supp/supp_s04_metric_correlations.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Recompute the 8-dataset x 12-method 21-metric table from raw .h5ad files & embeddings:
python scripts/reproduce_benchmark.py \
    --data_dir ./data \
    --k 50 \
    --output_csv results/source_data/supp/supp_s01_s03_all21_metrics_postfix.csv
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s01_s03_all21_metrics_postfix.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s01_s03_all21_metrics_postfix.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Plotting)

:::{dropdown} Upstream data-generation script (`scripts/reproduce_benchmark.py`)
```{literalinclude} ../../../scripts/reproduce_benchmark.py
:language: python
:linenos:
```
:::

:::{dropdown} Standalone plotting script (`scripts/figures/supp/supp_s04_metric_correlations.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s04_metric_correlations.py
:language: python
:linenos:
```
:::
