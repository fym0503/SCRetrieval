# Supplementary Figures S20–S21: Multi-Dataset Marker Recovery (R2 Post-Fix)

CellMarker 2.0 Top-100 marker recall across Pancreas, Arterial-RCA, Arterial-Aorta, and Limb-Embryo (S20) and retrieval-accuracy vs. marker-recovery correlations (S21) using R2 post-fix retrieval results.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s20_marker_recovery_4datasets.png
:alt: Supplementary Figure 20: Marker Recovery Across 4 Additional Datasets (R2 Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 20: Marker Recovery Across 4 Additional Datasets (R2 Post-Fix)
```
```{figure} ../../_static/reproduced/supp/supp_s21_accuracy_marker_correlation.png
:alt: Supplementary Figure 21: Retrieval Accuracy vs. Marker Recovery Across 5 Datasets (R2 Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 21: Retrieval Accuracy vs. Marker Recovery Across 5 Datasets (R2 Post-Fix)
```

---

## How to Reproduce

```bash
python scripts/figures/supp/supp_s20_s21_marker_recovery.py --out-dir results/figures/supp
```

---

## Bundled Source Data

**`results/source_data/supp/supp_s20_s21_marker_recovery_postfix.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s20_s21_marker_recovery_postfix.csv
:language: text
:lines: 1-10
```

---

## Standalone Plotting Script

:::{dropdown} Expand full Python source code (`scripts/figures/supp/supp_s20_s21_marker_recovery.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s20_s21_marker_recovery.py
:language: python
:linenos:
```
:::
