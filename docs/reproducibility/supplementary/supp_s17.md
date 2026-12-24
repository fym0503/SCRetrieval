# Supplementary Figure S17: Fixed vs. Adaptive Neighborhoods for Common Cells in Pancreas

Neighborhood-size sensitivity on the **6 common Pancreas cell types** (`alpha`, `beta`, `ductal`, `acinar`, `delta`, `gamma`; `≥ 5%` of reference cells; **747 matched common queries** across 11 embedding models):

- **Panels a–f**: Top-100 marker recall across fixed neighborhood sizes $K \in \{50, 100, 200, 500, 1000\}$ (plus $K = 2000$ for `alpha`) compared with the equal-weight mean of label-free **Adaptive-1000** (`w = 10`) selection.
- **Panels g–l**: Query-level Top-$K$ Average Accuracy versus Top-100 Marker Recall at $K = 50, 100, 200, 500, 1000$, and $2000$ (`alpha`) with exact Spearman rank correlations ($\rho$) across all 11 models.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s17_fixed_adaptive_common.png
:alt: Supplementary Figure 17: Fixed vs. adaptive neighborhoods for common-cell marker recovery in Pancreas
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 17: Fixed vs. adaptive neighborhoods and Top-K accuracy–marker coupling for common Pancreas cell types.
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s17_fixed_adaptive_common.py \
    --out results/figures/supp/supp_s17_fixed_adaptive_common.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Recompute supp_s17af_common_curves.csv, supp_s17gl_scatter.csv, and supp_s17gl_spearman.csv
# directly from pancreas.h5ad (4 splits, exact 747 sampled common queries), 11 embeddings,
# local_window_adaptive.py (width=10 on Top-1000), and CellMarker 2.0 Human annotations:
python scripts/aggregation/aggregate_supp_s15_s19_markers.py \
    --tasks s16_s17 \
    --pancreas-h5ad data/Pancreas/pancreas.h5ad \
    --pancreas-splits-dir data/Pancreas \
    --pancreas-emb-dir embeddings/Pancreas \
    --cellmarker-xlsx data/annotations/Cell_marker_Human.xlsx \
    --output-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s17af_common_curves.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s17af_common_curves.csv
:language: text
:lines: 1-10
```

**`results/source_data/supp/supp_s17gl_spearman.csv`** (exact full-cohort Spearman $\rho$):

```{literalinclude} ../../../results/source_data/supp/supp_s17gl_spearman.csv
:language: text
```

---

## Source Code (Data Generation & Plotting)

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_supp_s15_s19_markers.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s15_s19_markers.py
:language: python
:linenos:
```
:::

:::{dropdown} Standalone plotting script (`scripts/figures/supp/supp_s17_fixed_adaptive_common.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s17_fixed_adaptive_common.py
:language: python
:linenos:
```
:::
