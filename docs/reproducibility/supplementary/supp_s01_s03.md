# Supplementary Figures S1–S3: All 21 Metrics Across 8 Benchmarks (R2 Post-Fix)

All 5 accuracy metrics, 2 batch-diversity metrics, and 14 fairness (1 − Gini) metrics across Cross-Platform (S1), Cross-Species (S2, R2 post-fix), and Cross-Technology (S3, R2 post-fix).

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s1_all_metrics.png
:alt: Supplementary Figure 1: Cross-Platform (PBMC-Ding, Pancreas)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 1: Cross-Platform (PBMC-Ding, Pancreas)
```
```{figure} ../../_static/reproduced/supp/supp_s2_all_metrics.png
:alt: Supplementary Figure 2: Cross-Species (Tabula, Cerebellum-dev, Muscle-Aging, R2 Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 2: Cross-Species (Tabula, Cerebellum-dev, Muscle-Aging, R2 Post-Fix)
```
```{figure} ../../_static/reproduced/supp/supp_s3_all_metrics.png
:alt: Supplementary Figure 3: Cross-Technology (Arterial-Aorta, Arterial-RCA, Limb-Embryo, R2 Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 3: Cross-Technology (Arterial-Aorta, Arterial-RCA, Limb-Embryo, R2 Post-Fix)
```

---

## How to Reproduce

```bash
python scripts/figures/supp/supp_s01_s02_s03_all_metrics.py --out-dir results/figures/supp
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

:::{dropdown} Expand full Python source code (`scripts/figures/supp/supp_s01_s02_s03_all_metrics.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s01_s02_s03_all_metrics.py
:language: python
:linenos:
```
:::
