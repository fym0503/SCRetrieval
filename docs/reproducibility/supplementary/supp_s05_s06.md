# Supplementary Figures S5–S6: Correctness vs. Batch Diversity (R2 Post-Fix)

AvgAcc@50 vs. Unconditional Normalized Batch Entropy colored by α-NDCG@50 across PBMC, Pancreas, Tabula, Muscle (S5) and Cerebellum, Aorta, RCA, Limb (S6) after R2 bug fixes.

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

```bash
python scripts/figures/supp/supp_s05_s06_correctness_diversity.py --out-dir results/figures/supp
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

:::{dropdown} Expand full Python source code (`scripts/figures/supp/supp_s05_s06_correctness_diversity.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s05_s06_correctness_diversity.py
:language: python
:linenos:
```
:::
