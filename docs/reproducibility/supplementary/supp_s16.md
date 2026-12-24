# Supplementary Figure S16: Adaptive Neighborhoods for Rare-Cell Marker Recovery in Pancreas

Label-free **local-window maximum-drop adaptive neighborhood selection** (`width = 10` on Top-50 cosine/Hamming similarities; implemented in `scripts/aggregation/local_window_adaptive.py`) evaluated on rare Pancreas cell populations (`< 1%` of reference cells after excluding the query platform) across all **12 retrieval methods** (including `CellFishing.jl`):

- **Panel a**: Pancreas reference cell counts (log scale) after excluding each query platform (`celseq`, `celseq2`, `fluidigmc1`, `smartseq2`), showing `[R]`, `[M]`, `[C]`, `[R/M]`, and `[M/C]` classifications.
- **Panels b–d**: Three SCimilarity rare-cell queries (`mast` in `celseq2`, `macrophage` in `smartseq2`, and zero-hit `mast` in `fluidigmc1`) contrasting Fixed Top-50 rankings with Adaptive local-window boundaries.
- **Panels e–g**: Top-100 marker Recall, Precision, and F1 on rare Pancreas queries across all 12 methods (averaging queries within platforms, then across platforms).

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s16_adaptive_rare.png
:alt: Supplementary Figure 16: Adaptive neighborhoods for rare-cell marker recovery in Pancreas
:align: center
:width: 98%
:figclass: repro-fig

Supplementary Figure 16: Adaptive local-window neighborhoods for rare-cell marker recovery in Pancreas across all 12 methods.
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s16_adaptive_rare.py \
    --out results/figures/supp/supp_s16_adaptive_rare.pdf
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

# Step 2: Recompute supp_s16a_ref_composition.csv, supp_s16bcd_examples.csv, and
# supp_s16efg_rare_summary.csv directly from pancreas.h5ad, 11 embeddings, CellFishing.jl,
# local_window_adaptive.py (width=10), and CellMarker 2.0 Human annotations:
python scripts/aggregation/aggregate_supp_s15_s19_markers.py \
    --tasks s16_s17 \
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

## Source Code (Data Generation & Plotting)

:::{dropdown} Adaptive boundary module (`scripts/aggregation/local_window_adaptive.py`)
```{literalinclude} ../../../scripts/aggregation/local_window_adaptive.py
:language: python
:linenos:
```
:::

:::{dropdown} CellFishing.jl similarity export script (`model_inference/cellfishing/run_cellfishing_with_similarities.jl`)
```{literalinclude} ../../../model_inference/cellfishing/run_cellfishing_with_similarities.jl
:language: julia
:linenos:
```
:::

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_supp_s15_s19_markers.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s15_s19_markers.py
:language: python
:linenos:
```
:::

:::{dropdown} Standalone plotting script (`scripts/figures/supp/supp_s16_adaptive_rare.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s16_adaptive_rare.py
:language: python
:linenos:
```
:::
