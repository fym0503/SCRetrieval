# Supplementary Figure S16: Adaptive Neighborhoods for Rare-Cell Marker Recovery in Pancreas

Label-free **local-window maximum-drop adaptive neighborhood selection** (`width = 10` on Top-50 similarities; `scripts/aggregation/local_window_adaptive.py`) evaluated on **74 rare Pancreas queries** (`< 1%` of reference cells) across all **12 retrieval methods** (including `CellFishing.jl`), split into three standalone per-panel scripts:

- **Panel a (`supp_s16a_ref_composition.py`)**: Pancreas reference cell counts (log scale) across the 4 excluded platforms.
- **Panels b–d (`supp_s16bcd_adaptive_examples.py`)**: Three SCimilarity rare-cell queries comparing Fixed Top-50 vs. Adaptive boundaries.
- **Panels e–g (`supp_s16efg_rare_summary.py`)**: 12-model rare-type Recall, Precision, and F1 comparison.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s16a_ref_composition.png
:alt: Supplementary Figure 16a: Pancreas reference cell-type composition
:align: center
:width: 68%
:figclass: repro-fig

Supplementary Figure 16a: Pancreas reference composition after excluding each query platform ([R], [M], [C], [R/M], [M/C]).
```

```{figure} ../../_static/reproduced/supp/supp_s16bcd_adaptive_examples.png
:alt: Supplementary Figure 16b-d: SCimilarity rare-cell adaptive neighborhood examples
:align: center
:width: 76%
:figclass: repro-fig

Supplementary Figure 16b–d: Three SCimilarity rare-cell queries contrasting Fixed Top-50 rankings with Adaptive (w = 10) boundaries.
```

```{figure} ../../_static/reproduced/supp/supp_s16efg_rare_summary.png
:alt: Supplementary Figure 16e-g: 12-model rare-cell marker Recall, Precision, and F1
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 16e–g: Rare-cell Top-100 marker Recall, Precision, and F1 across all 12 methods in Pancreas.
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot Per-Panel from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s16a_ref_composition.py     --out results/figures/supp/supp_s16a_ref_composition.pdf
python scripts/figures/supp/supp_s16bcd_adaptive_examples.py --out results/figures/supp/supp_s16bcd_adaptive_examples.pdf
python scripts/figures/supp/supp_s16efg_rare_summary.py      --out results/figures/supp/supp_s16efg_rare_summary.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Step 1 (optional): Export CellFishing.jl neighbors + estimated cosine similarities for splits 1..4
julia model_inference/cellfishing/run_cellfishing_with_similarities.jl \
    results/cellfishing_pancreas/pan_s1_ref.h5 \
    results/cellfishing_pancreas/pan_s1_qry.h5 \
    results/cellfishing_pancreas/pan_s1_idx.tsv \
    results/cellfishing_pancreas/pan_s1_sim.tsv 50

# Step 2: Recompute supp_s16a_ref_composition.csv, supp_s16bcd_examples.csv, and supp_s16efg_rare_summary.csv:
python scripts/aggregation/aggregate_supp_s16_adaptive_rare.py \
    --pancreas-h5ad data/Pancreas/pancreas.h5ad \
    --pancreas-splits-dir data/Pancreas \
    --pancreas-emb-dir embeddings/Pancreas \
    --cellmarker-xlsx data/annotations/Cell_marker_Human.xlsx \
    --cellfishing-dir results/cellfishing_pancreas \
    --output-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s16a_ref_composition.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s16a_ref_composition.csv
:language: text
:lines: 1-10
```

**`results/source_data/supp/supp_s16efg_rare_summary.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s16efg_rare_summary.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Per-Panel Plotting)

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_supp_s16_adaptive_rare.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s16_adaptive_rare.py
:language: python
:linenos:
```
:::

:::{dropdown} Adaptive boundary module (`scripts/aggregation/local_window_adaptive.py`)
```{literalinclude} ../../../scripts/aggregation/local_window_adaptive.py
:language: python
:linenos:
```
:::

:::{dropdown} CellFishing.jl similarity export (`model_inference/cellfishing/run_cellfishing_with_similarities.jl`)
```{literalinclude} ../../../model_inference/cellfishing/run_cellfishing_with_similarities.jl
:language: julia
:linenos:
```
:::

:::{dropdown} Panel a plotting script (`scripts/figures/supp/supp_s16a_ref_composition.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s16a_ref_composition.py
:language: python
:linenos:
```
:::

:::{dropdown} Panels b–d plotting script (`scripts/figures/supp/supp_s16bcd_adaptive_examples.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s16bcd_adaptive_examples.py
:language: python
:linenos:
```
:::

:::{dropdown} Panels e–g plotting script (`scripts/figures/supp/supp_s16efg_rare_summary.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s16efg_rare_summary.py
:language: python
:linenos:
```
:::
