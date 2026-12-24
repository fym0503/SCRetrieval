# Supplementary Figures S39–S40: In-House AD scRNA & ST Metrics (Post-Fix)

Retrieval Accuracy, Diversity, and Fairness across all 12 methods on in-house AD scRNA-seq (S39) and spatial transcriptomics (S40) for Cell Type and Cell Type + Condition, with R1-corrected metrics and fixed CellFishing.jl.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s39_inhouse_sc_metrics.png
:alt: Supplementary Figure 39: In-House AD scRNA-seq Full Metrics (Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 39: In-House AD scRNA-seq Full Metrics (Post-Fix)
```
```{figure} ../../_static/reproduced/supp/supp_s40_inhouse_st_metrics.png
:alt: Supplementary Figure 40: In-House AD ST Full Metrics (Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 40: In-House AD ST Full Metrics (Post-Fix)
```

---

## How to Reproduce

```bash
python scripts/figures/supp/supp_s39_s40_inhouse_ad_metrics.py --out-dir results/figures/supp
```

---

## Bundled Source Data

**`results/source_data/supp/supp_s40_inhouse_st_full_metrics.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s40_inhouse_st_full_metrics.csv
:language: text
:lines: 1-10
```

---

## Standalone Plotting Script

:::{dropdown} Expand full Python source code (`scripts/figures/supp/supp_s39_s40_inhouse_ad_metrics.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s39_s40_inhouse_ad_metrics.py
:language: python
:linenos:
```
:::
