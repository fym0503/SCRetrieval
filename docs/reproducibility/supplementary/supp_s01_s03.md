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

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s01_cross_platform.py --out results/figures/supp/supp_s1_all_metrics.pdf
python scripts/figures/supp/supp_s02_cross_species.py  --out results/figures/supp/supp_s2_all_metrics.pdf
python scripts/figures/supp/supp_s03_cross_tech.py     --out results/figures/supp/supp_s3_all_metrics.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Recompute all 21 official metrics across all 8 datasets x 12 methods from raw .h5ad & embeddings:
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

## Source Code (Data Generation & Per-Figure Plotting)

:::{dropdown} Upstream data-generation script (`scripts/reproduce_benchmark.py`)
```{literalinclude} ../../../scripts/reproduce_benchmark.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S1 plotting script (`scripts/figures/supp/supp_s01_cross_platform.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s01_cross_platform.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S2 plotting script (`scripts/figures/supp/supp_s02_cross_species.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s02_cross_species.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S3 plotting script (`scripts/figures/supp/supp_s03_cross_tech.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s03_cross_tech.py
:language: python
:linenos:
```
:::
