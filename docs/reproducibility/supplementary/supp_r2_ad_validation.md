# R2 Supplementary Figures (Figs R6–R8): Independent AD Validation (125 Slices & IHC)

Multi-model replication across **45 human cortical slices** (GSE220442 MTG, GSE233208 PFC; **Fig R6**), **80 longitudinal mouse 5xFAD slices** (**Fig R7**), and **10 Visium-SPG slices** with physical Aβ/pTau immunofluorescence (**Fig R8**), split into three standalone per-figure scripts.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_r2_figr6_human_45slices.png
:alt: R2 Fig R6: Cortical GM vs. WM separation across 45 human AD slices
:align: center
:width: 68%
:figclass: repro-fig

R2 Fig R6: Cortical gray-matter vs. white-matter retrieval similarity separation across 45 independent human AD slices.
```

```{figure} ../../_static/reproduced/supp/supp_r2_figr7_mouse_5xfad.png
:alt: R2 Fig R7: Longitudinal 5xFAD vs. WT trajectory across 80 mouse brain slices
:align: center
:width: 68%
:figclass: repro-fig

R2 Fig R7: Longitudinal 5xFAD vs. WT pathology Cohen's d trajectory (4–12 months) across 80 mouse slices.
```

```{figure} ../../_static/reproduced/supp/supp_r2_figr8_visium_spg_ihc.png
:alt: R2 Fig R8: Visium-SPG physical Aβ IHC and PIG coupling across 10 slices
:align: center
:width: 68%
:figclass: repro-fig

R2 Fig R8: Visium-SPG domain-residualized and depth-adjusted Spearman ρ with physical Aβ immunofluorescence and PIG scores.
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot Per-Figure from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_r2_figr6_human_45slices.py --out results/figures/supp/supp_r2_figr6_human_45slices.pdf
python scripts/figures/supp/supp_r2_figr7_mouse_5xfad.py    --out results/figures/supp/supp_r2_figr7_mouse_5xfad.pdf
python scripts/figures/supp/supp_r2_figr8_visium_spg_ihc.py --out results/figures/supp/supp_r2_figr8_visium_spg_ihc.pdf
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

## Source Code (Data Generation & Per-Figure Plotting)

:::{dropdown} Upstream 125-slice AD evaluation (`r2_benchmarks/eval_multimodel_125slices.py`)
```{literalinclude} ../../../r2_benchmarks/eval_multimodel_125slices.py
:language: python
:linenos:
```
:::

:::{dropdown} Upstream Visium-SPG IHC evaluation (`r2_benchmarks/eval_visium_spg_ad_all4.py`)
```{literalinclude} ../../../r2_benchmarks/eval_visium_spg_ad_all4.py
:language: python
:linenos:
```
:::

:::{dropdown} Fig R6 plotting script (`scripts/figures/supp/supp_r2_figr6_human_45slices.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_r2_figr6_human_45slices.py
:language: python
:linenos:
```
:::

:::{dropdown} Fig R7 plotting script (`scripts/figures/supp/supp_r2_figr7_mouse_5xfad.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_r2_figr7_mouse_5xfad.py
:language: python
:linenos:
```
:::

:::{dropdown} Fig R8 plotting script (`scripts/figures/supp/supp_r2_figr8_visium_spg_ihc.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_r2_figr8_visium_spg_ihc.py
:language: python
:linenos:
```
:::
