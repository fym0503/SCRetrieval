# R2 Supplementary Figure (Fig R1): End-to-End Annotation Across 5 Regimes

Head-to-head comparison of CellTypist, scANVI, scANVI+scArches, fine-tuned FMs, and frozen retrieval FMs across Pancreas, PBMC-2026, Cerebellum-dev, Arterial-Aorta, and the 500k 6-Organ Atlas.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_r2_end2end_annotation.png
:alt: R2 Fig R1: End-to-End Label Transfer vs. Retrieval Benchmarks
:align: center
:width: 96%
:figclass: repro-fig

R2 Fig R1: End-to-End Label Transfer vs. Retrieval Benchmarks
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_r2_end2end_annotation.py \
    --out results/figures/supp/supp_r2_end2end_annotation.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# 1. CellTypist & scANVI / scArches on core benchmarks:
python r2_benchmarks/run_celltypist_3datasets.py
python r2_benchmarks/run_gpu0_merfish_and_scanvi.py

# 2. 500k 6-Organ Multi-Atlas benchmark (all 11 methods + Cell Ontology hierarchy):
python r2_benchmarks/large_atlas_and_gfv1/build_large_multiorgan_atlas.py
python r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py --mode cpu  # also gpu1_fast, gpu1_scgpt_ft, gpu0_gf, merge

# 3. Compile unified 5-regime summary table (supp_r2_end2end_5regimes.csv):
python r2_benchmarks/large_atlas_and_gfv1/build_end2end_v3_and_plot_figr1.py
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_r2_end2end_5regimes.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_r2_end2end_5regimes.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Plotting)

:::{dropdown} Upstream 500k 6-Organ benchmark runner (`r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py`)
```{literalinclude} ../../../r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py
:language: python
:linenos:
```
:::

:::{dropdown} Upstream 5-regime table compiler (`r2_benchmarks/large_atlas_and_gfv1/build_end2end_v3_and_plot_figr1.py`)
```{literalinclude} ../../../r2_benchmarks/large_atlas_and_gfv1/build_end2end_v3_and_plot_figr1.py
:language: python
:linenos:
```
:::

:::{dropdown} Standalone plotting script (`scripts/figures/supp/supp_r2_end2end_annotation.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_r2_end2end_annotation.py
:language: python
:linenos:
```
:::
