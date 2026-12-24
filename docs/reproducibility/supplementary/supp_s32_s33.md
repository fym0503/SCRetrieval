# Supplementary Figures S32–S33: PBMC-Ding Protocol Benchmarks (R1-Synced)

FM vs. TM Cohen's d effect sizes across all 5 R1-corrected accuracy metrics (S32) and full 12 methods × 9 sequencing protocols heatmaps (S33) on PBMC-Ding.

> **Metric parity note:** `supp_s32_protocol_effect_sizes.csv` and Main Figure 5c (`fig5c_protocol_variance.csv`) both use the R1-corrected binary nDCG definition across all 5 metrics (`MAP`, `MRR`, `NDCG`, `AvgAcc`, `VoteAcc`). In `supp_s33_protocol_methods_5metrics.csv`, `MAP`, `MRR`, `AvgAcc`, and `VoteAcc` reproduce `supp_s32_protocol_effect_sizes.csv` to `0.0000` Cohen's $d$ difference; recomputing the per-protocol `NDCG` rows from raw PBMC-Ding embeddings with `quantitative_metrics/metrics.py` updates `NDCG` to full R1 parity as well.

## Reproduced Output

```{figure} ../../_static/reproduced/supp/supp_s32_protocol_effect_sizes.png
:alt: Supplementary Figure 32: Sequencing-Protocol FM vs. TM Effect Sizes (R1-Synced)
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 32: Sequencing-Protocol FM vs. TM Effect Sizes (R1-Synced)
```
```{figure} ../../_static/reproduced/supp/supp_s33_protocol_5metrics.png
:alt: Supplementary Figure 33: 12 Methods × 9 Protocols Across 5 Accuracy Metrics
:align: center
:width: 96%
:figclass: repro-fig

Supplementary Figure 33: 12 Methods × 9 Protocols Across 5 Accuracy Metrics
```

---

## How to Reproduce

::::{tab-set}

:::{tab-item} Plot Per-Figure from Bundled Source Data (Fast Track)
```bash
python scripts/figures/supp/supp_s32_protocol_effect_sizes.py --out results/figures/supp/supp_s32_protocol_effect_sizes.pdf
python scripts/figures/supp/supp_s33_protocol_5metrics.py     --out results/figures/supp/supp_s33_protocol_5metrics.pdf
```
:::

:::{tab-item} Regenerate Source Data from Raw Inputs (Full Pipeline)
```bash
# Re-aggregate supp_s32_protocol_effect_sizes.csv and supp_s33_protocol_methods_5metrics.csv
# directly from per-protocol PBMC-Ding retrieval metric CSVs:
python scripts/aggregation/aggregate_fig5_protocol.py \
    --protocol-dir results/pbmc_protocol_metrics \
    --fig5-out-dir results/source_data/fig5 \
    --supp-out-dir results/source_data/supp
```
:::

::::

---

## Bundled Source Data

**`results/source_data/supp/supp_s32_protocol_effect_sizes.csv`** (preview):

```{literalinclude} ../../../results/source_data/supp/supp_s32_protocol_effect_sizes.csv
:language: text
:lines: 1-10
```

---

## Source Code (Data Generation & Per-Figure Plotting)

:::{dropdown} Upstream data-generation script (`scripts/aggregation/aggregate_fig5_protocol.py`)
```{literalinclude} ../../../scripts/aggregation/aggregate_fig5_protocol.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S32 plotting script (`scripts/figures/supp/supp_s32_protocol_effect_sizes.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s32_protocol_effect_sizes.py
:language: python
:linenos:
```
:::

:::{dropdown} Figure S33 plotting script (`scripts/figures/supp/supp_s33_protocol_5metrics.py`)
```{literalinclude} ../../../scripts/figures/supp/supp_s33_protocol_5metrics.py
:language: python
:linenos:
```
:::
