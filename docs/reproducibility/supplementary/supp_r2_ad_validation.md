# R2 Supplementary Figures (Response Figs R8–R11): Independent AD Validation (135 Visium Sections & Physical IF)

Multi-model replication across **135 public Visium sections** (`391,108` spots): **45 human cortical slices** (`GSE220442` MTG 6 slices, `GSE233208` PFC 39 slices / 39 curated donors), **80 longitudinal mouse 5xFAD slices**, and **10 human ITC Visium-SPG slices** with paired physical anti-A$\beta$/pTau immunofluorescence, split into three standalone per-figure scripts.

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
# 1. Baseline SCimilarity retrieval across 125 public MTG + PFC + 5xFAD slices:
python r2_benchmarks/run_ad_public_validation.py

# 2. Extract multi-model embeddings (scGPT, CellPLM, Geneformer-12L-30M) and run 1M GPU retrieval:
python r2_benchmarks/extract_scgpt_embs.py
python r2_benchmarks/extract_cellplm_and_gf_embs.py both
python r2_benchmarks/run_1m_gpu_retrieval.py --model cellplm --qry_npz path/to/qry.npz --out_npz path/to/out.npz

# 3. Evaluate GM/WM specificity (45 human slices, 39 curated PFC donors) & longitudinal 5xFAD pathology (80 mouse slices):
python r2_benchmarks/eval_multimodel_125slices.py

# 4. Evaluate physical Aβ / pTau immunofluorescence correlation on 10 Visium-SPG slices:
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
