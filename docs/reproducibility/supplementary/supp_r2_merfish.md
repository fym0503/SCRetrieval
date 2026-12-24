# R2 Supplementary Figure (Fig R5): MERFISH 291-Gene Shared Panel Panel Decomposition

Controlled decomposition separating targeted 291-gene panel truncation from scRNA-to-MERFISH cross-modality shift across retrieval models.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_r2_merfish_295_control.png
:alt: R2 Fig R5: Targeted 291-Gene Shared Panel Panel vs. Cross-Modality Shift
:align: center
:width: 96%
:figclass: repro-fig

R2 Fig R5: Targeted 291-Gene Shared Panel Panel vs. Cross-Modality Shift
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_r2_merfish_control.py \
    --out results/figures/supp/supp_r2_merfish_295_control.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Run targeted 291-gene truncation vs. scRNA-to-MERFISH cross-modality control across retrieval models:
python r2_benchmarks/run_gpu0_merfish_and_scanvi.py
python r2_benchmarks/large_atlas_and_gfv1/run_merfish_gf_v1.py
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_r2_merfish_295_control.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_r2_merfish_295_control.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Plotting)

:::{dropdown} Upstream MERFISH 295-gene control runner (`r2_benchmarks/run_gpu0_merfish_and_scanvi.py`)
```{literalinclude} ../../../r2_benchmarks/run_gpu0_merfish_and_scanvi.py
:language: python
:linenos:
```
:::

:::{dropdown} Upstream Geneformer v1 MERFISH control (`r2_benchmarks/large_atlas_and_gfv1/run_merfish_gf_v1.py`)
```{literalinclude} ../../../r2_benchmarks/large_atlas_and_gfv1/run_merfish_gf_v1.py
:language: python
:linenos:
```
:::

:::{dropdown} Standalone plotting script (`scripts/figures/supp/supp_r2_merfish_control.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_r2_merfish_control.py
:language: python
:linenos:
```
:::
