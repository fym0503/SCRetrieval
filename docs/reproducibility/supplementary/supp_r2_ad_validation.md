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

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_r2_ad_public_validation.py \
    --out results/figures/supp/supp_r2_ad_public_validation.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# 1. Extract multi-model embeddings (scGPT, CellPLM, Geneformer, SCimilarity) across 125 public AD slices:
python r2_benchmarks/extract_scgpt_embs.py
python r2_benchmarks/extract_cellplm_and_gf_embs.py
python r2_benchmarks/run_scimilarity_all4.py

# 2. Evaluate GM/WM specificity (45 human slices) & longitudinal 5xFAD pathology (80 mouse slices):
python r2_benchmarks/eval_multimodel_125slices.py

# 3. Evaluate physical Aβ / pTau immunofluorescence correlation on 10 Visium-SPG slices:
python r2_benchmarks/eval_visium_spg_ad_all4.py
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_r2_ad_gm_wm_45slices.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_r2_ad_gm_wm_45slices.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Plotting)

:::{dropdown} Upstream 125-slice AD evaluation script (`r2_benchmarks/eval_multimodel_125slices.py`)
```{literalinclude} ../../../r2_benchmarks/eval_multimodel_125slices.py
:language: python
:linenos:
```
:::

:::{dropdown} Upstream Visium-SPG Aβ/pTau IHC evaluation (`r2_benchmarks/eval_visium_spg_ad_all4.py`)
```{literalinclude} ../../../r2_benchmarks/eval_visium_spg_ad_all4.py
:language: python
:linenos:
```
:::

:::{dropdown} Standalone plotting script (`scripts/figures/supp/supp_r2_ad_public_validation.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_r2_ad_public_validation.py
:language: python
:linenos:
```
:::
