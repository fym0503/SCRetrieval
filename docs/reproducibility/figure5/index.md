# Figure 5: Challenges & Optimization

Characterizes failure modes driven by rare cell types (5a–5b), sequencing protocol variance (5c), and in vitro drug perturbations (5d), followed by two optimization strategies: Compress-Adapt VAE bottlenecks (5f–5h) and multi-objective scGPT fine-tuning (5i–5k).

## One-Command Figure Runner

::::{tab-set}

:::{tab-item} Fast Track (Bundled Source CSVs)
```bash
bash scripts/reproduce/reproduce_fig5.sh --mode fast --out-dir ./results/figures
```
:::

:::{tab-item} Full End-to-End Pipeline
```bash
bash scripts/reproduce/reproduce_fig5.sh --mode full --data-dir ./data --out-dir ./results/figures
```
:::

::::

---

## Subpanel Gallery (Click Any Panel for Code, Data & Output)

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Fig. 5a — Abundance Correlation
:link: fig5a
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig5/fig5a_abundance_corr.png
:alt: Figure 5a: Cell-Type Abundance vs. Accuracy Correlation
```
Violin plot of dataset-level Pearson correlations between cell-type abundance rank and retrieval MAP across all 12 methods (also supports `--metric nDCG`).
:::
:::{grid-item-card} Fig. 5b — Rare (<100) vs. Abundant (>2,000)
:link: fig5b
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig5/fig5b_abundance_tertiles.png
:alt: Figure 5b: Rare (<100) vs. Abundant (>2,000) Architecture Comparison
```
Paired cell-type MAP comparison separating Parametric Traditional Models (`scVI`, `LDVAE`, `PCA`, `CellBlast`), Pretrained Foundation Models (7 FMs), and non-parametric LSH (`CellFishing.jl`) on Rare (`<100` cells, `n = 15`) versus Abundant (`>2,000` cells, `n = 41`) cell types with two-sided paired Wilcoxon signed-rank tests.
:::
:::{grid-item-card} Fig. 5c — Protocol Variance Heatmap
:link: fig5c
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig5/fig5c_protocol_variance.png
:alt: Figure 5c: PBMC Protocol Variance Heatmap
```
Three-column heatmap across all 9 PBMC-Ding sequencing protocols displaying FM-vs-TM Cohen's d effect size, mean read depth, and overall retrieval accuracy with independent per-column Blues normalization.
:::
:::{grid-item-card} Fig. 5d — sci-Plex3 Perturbation UMAP
:link: fig5d
:link-type: doc
:class-body: thumb-card

*Requires raw `.h5ad` / upstream archive (standalone script & CLI documented inside).*

UMAP projection of SCimilarity embeddings on the sci-Plex3 in vitro cell-line perturbation dataset (MCF7, K562, A549) colored by the top 10 drug conditions (or `--color-by pathway`).
:::
:::{grid-item-card} Fig. 5f — Compress-Adapt Accuracy
:link: fig5f
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig5/fig5f_compress_adapt_acc.png
:alt: Figure 5f: Compress-Adapt Retrieval Accuracy
```
Cell-type retrieval accuracy on Pancreas Smart-seq2 comparing Original foundation model embeddings against Compress-Adapt VAE bottlenecks (VAE-32, VAE-64, VAE-128) and the scVI baseline.
:::
:::{grid-item-card} Fig. 5g — Compress-Adapt Diversity
:link: fig5g
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig5/fig5g_compress_adapt_div.png
:alt: Figure 5g: Compress-Adapt Batch Diversity
```
Batch diversity on Pancreas Smart-seq2 comparing Original foundation model embeddings against Compress-Adapt VAE bottlenecks (VAE-32, VAE-64, VAE-128) and the scVI baseline.
:::
:::{grid-item-card} Fig. 5h — Compress-Adapt Fairness
:link: fig5h
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig5/fig5h_compress_adapt_fair.png
:alt: Figure 5h: Compress-Adapt Retrieval Fairness
```
Retrieval fairness (1 - Gini) on Pancreas Smart-seq2 comparing Original foundation model embeddings against Compress-Adapt VAE bottlenecks (VAE-32, VAE-64, VAE-128) and the scVI baseline.
:::
:::{grid-item-card} Fig. 5i — scGPT Fine-Tuning Accuracy
:link: fig5i
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig5/fig5i_finetune_acc_3d.png
:alt: Figure 5i: scGPT Fine-Tuning Accuracy (3D Cube)
```
3D factorial objective cube showing Pancreas Retrieval Accuracy across ECS ∈ {0, 0.8}, DAB ∈ {0, 1}, and DSBN ∈ {0, 1} alongside the zero-shot Pre-trained baseline (0.82).
:::
:::{grid-item-card} Fig. 5j — scGPT Fine-Tuning Diversity
:link: fig5j
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig5/fig5j_finetune_div_3d.png
:alt: Figure 5j: scGPT Fine-Tuning Diversity (3D Cube)
```
3D factorial objective cube showing Pancreas Retrieval Diversity across ECS ∈ {0, 0.8}, DAB ∈ {0, 1}, and DSBN ∈ {0, 1} alongside the zero-shot Pre-trained baseline (0.43).
:::
:::{grid-item-card} Fig. 5k — scGPT Fine-Tuning Fairness
:link: fig5k
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig5/fig5k_finetune_fair_3d.png
:alt: Figure 5k: scGPT Fine-Tuning Fairness (3D Cube)
```
3D factorial objective cube showing Pancreas Retrieval Fairness (1 - Gini) across ECS ∈ {0, 0.8}, DAB ∈ {0, 1}, and DSBN ∈ {0, 1} alongside the zero-shot Pre-trained baseline (0.80).
:::

::::

```{toctree}
:maxdepth: 1
:hidden:

fig5a
fig5b
fig5c
fig5d
fig5f
fig5g
fig5h
fig5i
fig5j
fig5k
```
