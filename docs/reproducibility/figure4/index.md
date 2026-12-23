# Figure 4: Novel Cell State Detection

Evaluates out-of-distribution novel cell state identification using Top-1 cosine similarity across four multi-platform and disease cohorts (PBMC, COVID, Pancreas, and Ionocyte).

## One-Command Figure Runner

::::{tab-set}

:::{tab-item} Fast Track (Bundled Source CSVs)
```bash
bash scripts/reproduce/reproduce_fig4.sh --mode fast --out-dir ./results/figures
```
:::

:::{tab-item} Full End-to-End Pipeline
```bash
bash scripts/reproduce/reproduce_fig4.sh --mode full --out-dir ./results/figures
```
:::

::::

---

## Subpanel Gallery (Click Any Panel for Code, Data & Output)

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Fig. 4c — 4-Dataset AUROC Boxplots
:link: fig4c
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig4/fig4c_auroc_benchmarks.png
:alt: Figure 4c: 4-Dataset AUROC Benchmarks
```
Horizontal AUROC boxplots across PBMC, COVID, Pancreas, and Ionocyte novel-cell-state benchmarks, ordered bottom-to-top by mean AUROC score.
:::
:::{grid-item-card} Fig. 4d — Wilcoxon Arrow Heatmap
:link: fig4d
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig4/fig4d_wilcoxon_heatmap.png
:alt: Figure 4d: Wilcoxon Signed-Rank Arrow Heatmap
```
Dual-triangle pairwise Wilcoxon signed-rank test heatmap on PBMC (lower-left) and Pancreas (upper-right). Arrows point toward the stronger model (* p < 0.05, ** p < 0.01).
:::

::::

```{toctree}
:maxdepth: 1
:hidden:

fig4c
fig4d
```
