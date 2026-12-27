# Supplementary Figures S20–S21: Multi-Dataset Marker Recovery

CellMarker 2.0 Top-100 marker recall across Pancreas, Arterial-RCA, Arterial-Aorta, and Limb-Embryo (S20) and retrieval-accuracy vs. marker-recovery correlations across all 5 datasets (S21), using the exact Scanpy Wilcoxon rank-sum + BH-FDR < 0.05 engine and unified PBMC-Ding `CellFishing.jl` metrics (`0.169003`, matching Main Figure 3b/c and S18–S19).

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

::::{tab-set}

:::{tab-item} Plot Per-Figure from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s20_marker_recovery_bars.py    --out results/figures/supp/supp_s20_marker_recovery_4datasets.pdf
python scripts/figures/supp/supp_s21_accuracy_marker_scatter.py --out results/figures/supp/supp_s21_accuracy_marker_correlation.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Recompute supp_s20_s21_marker_recovery_postfix.csv from raw .h5ad files, R2 post-fix
# embeddings, CellFishing.jl neighbors, and CellMarker 2.0 Human/Mouse annotations:
python scripts/aggregation/aggregate_supp_s20_s21_markers.py \
    --data-dir ./data \
    --cellmarker-human data/annotations/Cell_marker_Human.xlsx \
    --cellmarker-mouse data/annotations/Cell_marker_Mouse.xlsx \
    --pbmc-marker-dir results/deg/marker_annotations \
    --fig2-csv results/source_data/fig2/fig2_benchmark_8ds_12methods.csv \
    --output results/source_data/supp/supp_s20_s21_marker_recovery_postfix.csv
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s20_s21_marker_recovery_postfix.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s20_s21_marker_recovery_postfix.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Per-Figure Plotting)

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_supp_s20_s21_markers.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s20_s21_markers.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S20 plotting script (`scripts/figures/supp/supp_s20_marker_recovery_bars.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s20_marker_recovery_bars.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S21 plotting script (`scripts/figures/supp/supp_s21_accuracy_marker_scatter.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s21_accuracy_marker_scatter.py
:language: python
:linenos:
```
:::
