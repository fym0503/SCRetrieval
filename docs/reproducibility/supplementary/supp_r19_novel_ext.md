# Extended Novel-Cell Benchmark: Leave-One-Cell-Type-Out Across 3 Additional Datasets

Leave-one-cell-type-out novel cell state detection across 360 experiments spanning **Arterial-Aorta** (6 held-out types), **Arterial-RCA** (6 held-out types), and **Muscle-Aging** (18 held-out types; common 78,323-cell query cohort across all 12 methods).

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_r19_novel_extension_3ds.png
:alt: Extended Novel-Cell Detection Benchmark across Aorta, RCA, and Muscle-Aging
:align: center
:width: 96%
:figclass: repro-fig

Extended leave-one-cell-type-out AUROC across Arterial-Aorta, Arterial-RCA, and Muscle-Aging (12 methods × 30 held-out populations = 360 experiments).
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_r19_novel_extension.py \
  --out results/figures/supp/supp_r19_novel_extension_3ds.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Evaluate all 12 methods from leave-one-cell-type-out similarity/distance score matrices:
python scripts/aggregation/aggregate_supp_s23_s29_novel.py \
  --novel-data-dir /path/to/data/novel \
  --output-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_r19_novel_extension_3ds.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_r19_novel_extension_3ds.csv
:language: text
:lines: 1-12
```

---

## Source Code

:::{dropdown} Upstream novel-cell aggregation script (`scripts/aggregation/aggregate_supp_s23_s29_novel.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s23_s29_novel.py
:language: python
:linenos:
```
:::

:::{dropdown} Plotting script (`scripts/figures/supp/supp_r19_novel_extension.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_r19_novel_extension.py
:language: python
:linenos:
```
:::
