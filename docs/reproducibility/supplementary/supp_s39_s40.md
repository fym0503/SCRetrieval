# Supplementary Figures S39–S40: In-House AD snRNA-seq & ST Metrics (Post-Fix)

Retrieval Accuracy, Diversity, and Fairness across all 12 methods on in-house AD snRNA-seq (S39; Manuscript R2 Supplementary Fig. 42) and spatial transcriptomics (S40; Manuscript R2 Supplementary Fig. 44) for Cell Type and Cell Type + Condition, with R1-corrected metrics and fixed CellFishing.jl.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s39_inhouse_sc_metrics.png
:alt: Supplementary Figure 39: In-House AD snRNA-seq Full Metrics (Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 39 (R2 Supplementary Fig. 42): In-House AD snRNA-seq Full Metrics (Post-Fix)
```
```{figure} ../../_static/reproduced/supp/supp_s40_inhouse_st_metrics.png
:alt: Supplementary Figure 40: In-House AD ST Full Metrics (Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 40 (R2 Supplementary Fig. 44): In-House AD ST Full Metrics (Post-Fix)
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot Per-Figure from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s39_inhouse_sc_metrics.py --out results/figures/supp/supp_s39_inhouse_sc_metrics.pdf
python scripts/figures/supp/supp_s40_inhouse_st_metrics.py --out results/figures/supp/supp_s40_inhouse_st_metrics.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Re-evaluate all official Accuracy, Diversity, and Fairness metrics on the in-house AD snRNA-seq
# and 3 spatial transcriptomics slices directly from retrieval CSVs & combined_reference.h5ad:
python scripts/aggregation/aggregate_fig6b_inhouse.py \
    --ref-h5ad data/AD_Atlas/combined_reference.h5ad \
    --sc-retrieval-dir results/inhouse_ad/sc \
    --st-retrieval-dirs results/inhouse_ad/st_slice1 results/inhouse_ad/st_slice2 results/inhouse_ad/st_slice3 \
    --k 50 \
    --fig6-out-dir results/source_data/fig6 \
    --supp-out-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s40_inhouse_st_full_metrics.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s40_inhouse_st_full_metrics.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Per-Figure Plotting)

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_fig6b_inhouse.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_fig6b_inhouse.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S39 plotting script (`scripts/figures/supp/supp_s39_inhouse_sc_metrics.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s39_inhouse_sc_metrics.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S40 plotting script (`scripts/figures/supp/supp_s40_inhouse_st_metrics.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s40_inhouse_st_metrics.py
:language: python
:linenos:
```
:::
