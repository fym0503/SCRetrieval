# R2 Supplementary Figure (Figs R6–R8): Independent AD Validation (125 Slices & IHC)

Multi-model replication across 45 human cortical slices (GSE220442 MTG, GSE233208 PFC), 80 longitudinal mouse 5xFAD slices, and 10 Visium-SPG slices with physical Aβ/pTau immunofluorescence.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_r2_ad_public_validation.png
:alt: R2 Figs R6–R8: Independent AD Spatial Validation Across 125 Slices & IHC
:align: center
:width: 96%
:figclass: repro-fig

R2 Figs R6–R8: Independent AD Spatial Validation Across 125 Slices & IHC
```

---

## How to Reproduce

```bash
python scripts/figures/supp/supp_r2_ad_public_validation.py --out results/figures/supp/supp_r2_ad_public_validation.pdf
```

---

## Bundled Source Data

**`results/source_data/supp/supp_r2_ad_gm_wm_45slices.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_r2_ad_gm_wm_45slices.csv
:language: text
:lines: 1-10
```

---

## Standalone Plotting Script

:::{dropdown} Expand full Python source code (`scripts/figures/supp/supp_r2_ad_public_validation.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_r2_ad_public_validation.py
:language: python
:linenos:
```
:::
