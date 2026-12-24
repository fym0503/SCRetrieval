# Supplementary Figures S11–S13: Retrieval Depth K Sensitivity (R2 Post-Fix)

Sensitivity of Retrieval Accuracy, Diversity, and Fairness to $K \in \{10, 20, 30, 50, 100\}$ on PBMC-Ding (S11), Arterial-Aorta (S12, R2 post-fix), and Cerebellum-dev (S13, R2 post-fix).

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

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s11_pbmc_k_sensitivity.py       --out results/figures/supp/supp_s11_pbmc_k_sensitivity.pdf
python scripts/figures/supp/supp_s12_aorta_k_sensitivity.py      --out results/figures/supp/supp_s12_aorta_k_sensitivity.pdf
python scripts/figures/supp/supp_s13_cerebellum_k_sensitivity.py --out results/figures/supp/supp_s13_cerebellum_k_sensitivity.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Re-evaluate Accuracy, Diversity, and Fairness across K in {10, 20, 30, 50, 100}
# on PBMC-Ding, Arterial-Aorta, and Cerebellum-dev from raw .h5ad files & embeddings:
python scripts/aggregation/aggregate_supp_s11_s13_k_sensitivity.py \
    --data-dir ./data \
    --output-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s11_s13_k_sensitivity_postfix.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s11_s13_k_sensitivity_postfix.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Per-Figure Plotting)

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_supp_s11_s13_k_sensitivity.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s11_s13_k_sensitivity.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S11 plotting script (`scripts/figures/supp/supp_s11_pbmc_k_sensitivity.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s11_pbmc_k_sensitivity.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S12 plotting script (`scripts/figures/supp/supp_s12_aorta_k_sensitivity.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s12_aorta_k_sensitivity.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S13 plotting script (`scripts/figures/supp/supp_s13_cerebellum_k_sensitivity.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s13_cerebellum_k_sensitivity.py
:language: python
:linenos:
```
:::
