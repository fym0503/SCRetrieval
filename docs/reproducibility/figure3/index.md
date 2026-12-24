# Figure 3: Marker Gene Recovery

Evaluates how well retrieved pseudo-replicate neighborhoods preserve differentially expressed genes (DEGs) and known cell-type markers from CellMarker 2.0 across all 9 PBMC sequencing platforms.

## One-Command Figure Runner

::::{tab-set}

:::{tab-item} Fast Track (Bundled Source CSVs)
```bash
bash scripts/reproduce/reproduce_fig3.sh --mode fast --out-dir ./results/figures
```
:::

:::{tab-item} Full End-to-End Pipeline
```bash
bash scripts/reproduce/reproduce_fig3.sh --mode full --out-dir ./results/figures
```
:::

::::

---

## Subpanel Gallery (Click Any Panel for Code, Data & Output)

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Fig. 3b — Top-100 Recall Violins
:link: fig3b
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig3/fig3b_top100_recall.png
:alt: Figure 3b: Top-100 Marker Recall Violins
```
Distribution of Top-100 known cell-type marker recall across 9 PBMC sequencing platforms for all 12 methods plus the Random baseline, sorted by mean recall.
:::
:::{grid-item-card} Fig. 3c — Critical Difference Diagram
:link: fig3c
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig3/fig3c_critical_difference.png
:alt: Figure 3c: Critical Difference Diagram
```
Friedman test followed by two-sided Conover-Friedman post-hoc critical difference diagram (pure SciPy + Matplotlib) ranking all 12 methods plus Random on Top-100 marker recall. Horizontal bars link statistically indistinguishable groups (p >= 0.05).
:::
:::{grid-item-card} Fig. 3d — DEG & Marker JSS Heatmap
:link: fig3d
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig3/fig3d_consistency_heatmap.png
:alt: Figure 3d: DEG & Marker Overlap Heatmap
```
Dual-triangle pairwise Jaccard Similarity Score (JSS) heatmap comparing Top-100 DEG overlap (lower-left triangle) and known biomarker overlap (upper-right triangle) across all 12 methods.
:::
:::{grid-item-card} Fig. 3e — DEG Detection Proportions
:link: fig3e
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig3/fig3e_deg_proportions.png
:alt: Figure 3e: DEG Detection Proportions (Top-3 FMs vs. VAE-TMs)
```
Comparison of per-cell DEG detection proportions (mean ± SD) between the Top-3 Foundation Models (UCE, SCimilarity, scMuLan) and VAE-based Traditional Methods (scVI, LDVAE, CellBlast) across 8 cell-type marker genes in Cytotoxic T, NK, CD14+ monocyte, and B cells.
:::

::::

```{toctree}
:maxdepth: 1
:hidden:

fig3b
fig3c
fig3d
fig3e
```
