# Supplementary Figures S30–S31: 5-Metric Abundance Analysis (R2 Post-Fix)

Per-cell-type abundance correlations (S30) and Rare/Medium/Abundant FM vs. TM comparisons (S31) across MAP, VoteAcc, AvgAcc, R1-corrected nDCG, and MRR using R2 post-fix outputs.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s30_abundance_5metrics_corr.png
:alt: Supplementary Figure 30: Cell-Type Abundance vs. 5 Accuracy Metrics (R2 Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 30: Cell-Type Abundance vs. 5 Accuracy Metrics (R2 Post-Fix)
```
```{figure} ../../_static/reproduced/supp/supp_s31_abundance_5metrics_tertiles.png
:alt: Supplementary Figure 31: FM vs. TM Across Abundance Tertiles (R2 Post-Fix + R1 nDCG)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 31: FM vs. TM Across Abundance Tertiles (R2 Post-Fix + R1 nDCG)
```

---

## How to Reproduce

```bash
python scripts/figures/supp/supp_s30_s31_rarity_5metrics.py --out-dir results/figures/supp
```

---

## Bundled Source Data

**`results/source_data/supp/supp_s31_abundance_5metrics_tertiles.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s31_abundance_5metrics_tertiles.csv
:language: text
:lines: 1-10
```

---

## Standalone Plotting Script

:::{dropdown} Expand full Python source code (`scripts/figures/supp/supp_s30_s31_rarity_5metrics.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s30_s31_rarity_5metrics.py
:language: python
:linenos:
```
:::
