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

```bash
python scripts/figures/supp/supp_s04_metric_correlations.py --out results/figures/supp/supp_s04_metric_correlations.pdf
```

---

## Bundled Source Data

**`results/source_data/supp/supp_s01_s03_all21_metrics_postfix.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s01_s03_all21_metrics_postfix.csv
:language: text
:lines: 1-10
```

---

## Standalone Plotting Script

:::{dropdown} Expand full Python source code (`scripts/figures/supp/supp_s04_metric_correlations.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s04_metric_correlations.py
:language: python
:linenos:
```
:::
