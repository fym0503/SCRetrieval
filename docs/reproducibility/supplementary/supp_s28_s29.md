# Supplementary Figures S28 & S29: Fixed-Ratio (10%) vs. Local-Window Adaptive Thresholding

Comparison of the fixed 10% similarity-percentile cutoff against label-free local-window maximum-drop adaptive thresholding (`window_size = max(5, round(0.05 * n))`, implemented in `downstream_analysis/novel_celltype_detection/adaptive_threshold.py`) across 1,620 novel-cell experiments spanning PBMC-Ding, Pancreas, COVID-19, and Ionocyte.

- **Supplementary Figure S28 (`supp_s28_adaptive_examples.py`)**: Four SCimilarity case studies contrasting ranked Top-1 similarity profiles under Fixed 10% vs. Adaptive cutoffs.
- **Supplementary Figure S29 (`supp_s29_adaptive_delta.py`)**: Percentage-point differences (`Adaptive - Fixed 10%`) in Precision, Recall, and F1 across all 12 methods and 4 datasets.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s28_adaptive_examples.png
:alt: Supplementary Figure 28: Fixed-ratio vs. adaptive threshold case studies
:align: center
:width: 90%
:figclass: repro-fig

Supplementary Figure 28: Four SCimilarity case studies comparing Fixed 10% and local-window adaptive cutoffs.
```

```{figure} ../../_static/reproduced/supp/supp_s29_adaptive_delta.png
:alt: Supplementary Figure 29: Percentage-point changes under adaptive thresholding
:align: center
:width: 92%
:figclass: repro-fig

Supplementary Figure 29: Model-level percentage-point changes (Adaptive minus Fixed 10%) in Precision, Recall, and F1.
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s28_adaptive_examples.py --out results/figures/supp/supp_s28_adaptive_examples.pdf
python scripts/figures/supp/supp_s29_adaptive_delta.py    --out results/figures/supp/supp_s29_adaptive_delta.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
python scripts/aggregation/aggregate_supp_s23_s29_novel.py \
  --novel-data-dir /path/to/data/novel \
  --output-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s29_adaptive_delta_pp.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s29_adaptive_delta_pp.csv
:language: text
:lines: 1-12
```

---

## Source Code

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_supp_s23_s29_novel.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_supp_s23_s29_novel.py
:language: python
:linenos:
```
:::

:::{dropdown} Adaptive threshold core (`downstream_analysis/novel_celltype_detection/adaptive_threshold.py`)
```{literalinclude} ../../../downstream_analysis/novel_celltype_detection/adaptive_threshold.py
:language: python
:linenos:
```
:::

:::{dropdown} S28 plotting script (`scripts/figures/supp/supp_s28_adaptive_examples.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s28_adaptive_examples.py
:language: python
:linenos:
```
:::

:::{dropdown} S29 plotting script (`scripts/figures/supp/supp_s29_adaptive_delta.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s29_adaptive_delta.py
:language: python
:linenos:
```
:::
