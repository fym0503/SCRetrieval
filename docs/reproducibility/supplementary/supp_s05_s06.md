# Supplementary Figures S5–S6: Correctness vs. Batch Diversity (R2 Post-Fix)

AvgAcc@50 vs. Unconditional Normalized Batch Entropy colored by Conditional Normalized Entropy (left) and α-NDCG@50 (right), together with the exact Random-retrieval star baseline, across PBMC, Pancreas, Tabula, Muscle (S5) and Cerebellum, Aorta, RCA, Limb (S6) after R2 bug fixes.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s5_correctness_diversity.png
:alt: Supplementary Figure 5: PBMC-Ding, Pancreas, Tabula, Muscle-Aging (R2 Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 5: PBMC-Ding, Pancreas, Tabula, Muscle-Aging (R2 Post-Fix)
```
```{figure} ../../_static/reproduced/supp/supp_s6_correctness_diversity.png
:alt: Supplementary Figure 6: Cerebellum-dev, Arterial-Aorta, Arterial-RCA, Limb-Embryo (R2 Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 6: Cerebellum-dev, Arterial-Aorta, Arterial-RCA, Limb-Embryo (R2 Post-Fix)
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s05_correctness_diversity.py --out results/figures/supp/supp_s5_correctness_diversity.pdf
python scripts/figures/supp/supp_s06_correctness_diversity.py --out results/figures/supp/supp_s6_correctness_diversity.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Recompute AvgAcc@50, Unconditional Normalized Batch Entropy, and α-NDCG@50 across all 8 benchmarks:
python scripts/reproduce_benchmark.py \
    --data_dir ./data \
    --k 50 \
    --output_csv results/source_data/supp/supp_s01_s03_all21_metrics_postfix.csv
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s05_s06_correctness_diversity.csv`** (preview; 8 datasets × 12 methods + Random baseline = 104 rows):

```{literalinclude} ../../../results/source_data/supp/supp_s05_s06_correctness_diversity.csv
:language: text
:lines: 1-14
```

---

## Source Code (Data Generation & Per-Figure Plotting)

:::{dropdown} Upstream data-generation script (`scripts/reproduce_benchmark.py`)
```{literalinclude} ../../../scripts/reproduce_benchmark.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S5 plotting script (`scripts/figures/supp/supp_s05_correctness_diversity.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s05_correctness_diversity.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S6 plotting script (`scripts/figures/supp/supp_s06_correctness_diversity.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s06_correctness_diversity.py
:language: python
:linenos:
```
:::
