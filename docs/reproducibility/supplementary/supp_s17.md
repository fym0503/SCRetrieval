# Supplementary Figure S17: Fixed vs. Adaptive Neighborhoods for Common Cells in Pancreas

Neighborhood-size sensitivity on the **6 common Pancreas cell types** (`alpha`, `beta`, `ductal`, `acinar`, `delta`, `gamma`; **747 matched common queries** across 11 embedding models), split into two standalone per-panel scripts:

- **Panels a–f (`supp_s17af_common_curves.py`)**: Marker recall across fixed $K \in \{50, 100, 200, 500, 1000\}$ (+ $2000$ for `alpha`) vs. Adaptive-1000 (`w = 10`).
- **Panels g–l (`supp_s17gl_accuracy_scatter.py`)**: Query-level Top-$K$ Average Accuracy vs. Marker Recall scatters with exact Spearman $\rho$.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s17af_common_curves.png
:alt: Supplementary Figure 17a-f: Fixed K vs. Adaptive-1000 recall curves across 6 common Pancreas cell types
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 17a–f: Fixed K vs. Adaptive-1000 (w = 10) marker recall across 6 common Pancreas cell types.
```

```{figure} ../../_static/reproduced/supp/supp_s17gl_accuracy_scatter.png
:alt: Supplementary Figure 17g-l: Top-K Average Accuracy vs. Marker Recall scatters
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 17g–l: Top-K Average Accuracy vs. Marker Recall coupling across K = 50 to 2,000 (Spearman ρ).
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot Per-Panel from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s17af_common_curves.py    --out results/figures/supp/supp_s17af_common_curves.pdf
python scripts/figures/supp/supp_s17gl_accuracy_scatter.py --out results/figures/supp/supp_s17gl_accuracy_scatter.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Recompute supp_s17af_common_curves.csv, supp_s17gl_scatter.csv, and supp_s17gl_spearman.csv
# directly from pancreas.h5ad (747 sampled common queries), 11 embeddings, and CellMarker 2.0:
python scripts/aggregation/aggregate_supp_s17_common_adaptive.py \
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

## Source Code (Data Generation & Per-Panel Plotting)

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_supp_s17_common_adaptive.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s17_common_adaptive.py
:language: python
:linenos:
```
:::

:::{dropdown} Panels a–f plotting script (`scripts/figures/supp/supp_s17af_common_curves.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s17af_common_curves.py
:language: python
:linenos:
```
:::

:::{dropdown} Panels g–l plotting script (`scripts/figures/supp/supp_s17gl_accuracy_scatter.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s17gl_accuracy_scatter.py
:language: python
:linenos:
```
:::
