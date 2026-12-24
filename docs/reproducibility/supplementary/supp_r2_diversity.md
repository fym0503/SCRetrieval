# R2 Supplementary Figure (Fig R5): Post-Fix Batch Diversity Diagnostics

Post-fix unconditional Normalized Entropy vs. relevance-aware α-NDCG@50 diagnostics across all 8 benchmark datasets (Minor Comment #4).

## Reproduced Output

```{figure} ../../_static/reproduced/supp/figr5_minor4_diversity.png
:alt: R2 Fig R5: Post-Fix Batch Diversity & α-NDCG Diagnostics
:align: center
:width: 96%
:figclass: repro-fig

R2 Fig R5: Post-Fix Batch Diversity & α-NDCG Diagnostics
```

---

## How to Reproduce

```bash
python r2_benchmarks/figures/figr5_minor4_diversity.py --out results/figures/supp/figr5_minor4_diversity.pdf
```

---

## Bundled Source Data

**`results/source_data/fig2/fig2_benchmark_8ds_12methods.csv`** (preview):

```{literalinclude} ../../../results/source_data/fig2/fig2_benchmark_8ds_12methods.csv
:language: text
:lines: 1-10
```

---

## Standalone Plotting Script

:::{dropdown} Expand full Python source code (`r2_benchmarks/figures/figr5_minor4_diversity.py`)
```{literalinclude} ../../../r2_benchmarks/figures/figr5_minor4_diversity.py
:language: python
:linenos:
```
:::
