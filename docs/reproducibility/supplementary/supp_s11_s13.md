# Supplementary Figures S11–S13: Retrieval Depth K Sensitivity (R2 Post-Fix)

Sensitivity of Retrieval Accuracy, Diversity, and Fairness to K ∈ {10, 20, 30, 50, 100} on PBMC-Ding (S11), Arterial-Aorta (S12, R2 post-fix), and Cerebellum-dev (S13, R2 post-fix).

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s11_pbmc_k_sensitivity.png
:alt: Supplementary Figure 11: PBMC-Ding K-Sensitivity
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 11: PBMC-Ding K-Sensitivity
```
```{figure} ../../_static/reproduced/supp/supp_s12_aorta_k_sensitivity.png
:alt: Supplementary Figure 12: Arterial-Aorta K-Sensitivity (R2 Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 12: Arterial-Aorta K-Sensitivity (R2 Post-Fix)
```
```{figure} ../../_static/reproduced/supp/supp_s13_cerebellum_k_sensitivity.png
:alt: Supplementary Figure 13: Cerebellum-dev K-Sensitivity (R2 Post-Fix)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 13: Cerebellum-dev K-Sensitivity (R2 Post-Fix)
```

---

## How to Reproduce

```bash
python scripts/figures/supp/supp_s11_s12_s13_k_sensitivity.py --out-dir results/figures/supp
```

---

## Bundled Source Data

**`results/source_data/supp/supp_s11_s13_k_sensitivity_postfix.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s11_s13_k_sensitivity_postfix.csv
:language: text
:lines: 1-10
```

---

## Standalone Plotting Script

:::{dropdown} Expand full Python source code (`scripts/figures/supp/supp_s11_s12_s13_k_sensitivity.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s11_s12_s13_k_sensitivity.py
:language: python
:linenos:
```
:::
