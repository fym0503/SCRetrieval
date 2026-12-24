# R2 Supplementary Figure (Fig R6): Post-Fix Batch Diversity Diagnostics

Post-fix unconditional Normalized Entropy vs. relevance-aware α-NDCG@50 diagnostics across all 8 benchmark datasets (Minor Comment #4).

## Reproduced Output

```{figure} ../../_static/reproduced/supp/figr5_minor4_diversity.png
:alt: R2 Fig R6: Post-Fix Batch Diversity & α-NDCG Diagnostics
:align: center
:width: 96%
:figclass: repro-fig

R2 Fig R6: Post-Fix Batch Diversity & α-NDCG Diagnostics
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot from Bundled Source Data (Fast Track)
```bash
python r2_benchmarks/figures/figr5_minor4_diversity.py \
    --out results/figures/supp/figr5_minor4_diversity.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Recompute post-fix Normalized Entropy@50, α-NDCG@50, and Accuracy across all 8 benchmarks:
python scripts/reproduce_benchmark.py \
    --data_dir ./data \
    --k 50 \
    --output_csv results/source_data/fig2/fig2_benchmark_8ds_12methods.csv
```
:::

::::

---

## Bundled Source Data

**`results/source_data/fig2/fig2_benchmark_8ds_12methods.csv`** (preview):

```{literalinclude} ../../../results/source_data/fig2/fig2_benchmark_8ds_12methods.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Plotting)

:::{dropdown} Upstream data-generation script (`scripts/reproduce_benchmark.py`)
```{literalinclude} ../../../scripts/reproduce_benchmark.py
:language: python
:linenos:
```
:::

:::{dropdown} Standalone plotting script (`r2_benchmarks/figures/figr5_minor4_diversity.py`)
```{literalinclude} ../../../r2_benchmarks/figures/figr5_minor4_diversity.py
:language: python
:linenos:
```
:::
