# Figure 2: Core Retrieval Benchmark

Evaluates all 12 single-cell search engines (7 foundation models and 5 traditional methods) across 8 cross-platform, cross-species, and cross-technology retrieval datasets using composite Retrieval Accuracy, Diversity, and Fairness.

## One-Command Figure Runner

::::{tab-set}

:::{tab-item} Fast Track (Bundled Source CSVs)
```bash
bash scripts/reproduce/reproduce_fig2.sh --mode fast --out-dir ./results/figures
```
:::

:::{tab-item} Full End-to-End Pipeline
```bash
bash scripts/reproduce/reproduce_fig2.sh --mode full --data-dir ./data --out-dir ./results/figures
```
:::

::::

---

## Subpanel Gallery (Click Any Panel for Code, Data & Output)

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Fig. 2a — Per-Dataset Bars
:link: fig2a
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig2/fig2a_dataset_bars.png
:alt: Figure 2a: Per-Dataset Performance Bars
```
Grouped bar charts showing composite Retrieval Accuracy, Diversity, and Fairness for all 12 methods on each of the 8 benchmark datasets (Pancreas, PBMC-Ding, Arterial-Aorta, Arterial-RCA, Tabula Sapiens/Muris, Cerebellum-dev, Muscle-Aging, and Limb-Embryo).
:::
:::{grid-item-card} Fig. 2b — Overall 8-Dataset Boxplots
:link: fig2b
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig2/fig2b_overall_boxplots.png
:alt: Figure 2b: Overall Summary Boxplots
```
Distributions of composite Retrieval Accuracy, Diversity, and Fairness across all 8 benchmark datasets for each of the 12 methods, ordered from highest to lowest mean score per metric category.
:::

::::

```{toctree}
:maxdepth: 1
:hidden:

fig2a
fig2b
```
