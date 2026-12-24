# Figure 6: AD Atlas & 100M Scalability

Demonstrates real-world patient scRNA-seq and MERFISH spatial retrieval against the Focused AD Atlas (>1M cells) and an Integrated 100M Atlas, characterizes computational scaling (6e–6f), and profiles the ADHC1 low-similarity spatial niche (6g–6j).

## One-Command Figure Runner

::::{tab-set}

:::{tab-item} Fast Track (Bundled Source CSVs)
```bash
bash scripts/reproduce/reproduce_fig6.sh --mode fast --out-dir ./results/figures
```
:::

:::{tab-item} Full End-to-End Pipeline
```bash
bash scripts/reproduce/reproduce_fig6.sh --mode full --shared-dir ./in_house_data/shared_data --out-dir ./results/figures
```
:::

::::

---

## Subpanel Gallery (Click Any Panel for Code, Data & Output)

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Fig. 6b — Focused AD Accuracy
:link: fig6b
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig6/fig6b_inhouse_accuracy.png
:alt: Figure 6b: Focused AD Atlas In-House Retrieval Accuracy
```
Retrieval accuracy (mean ± SD across all 5 accuracy metrics, with individual metric triangles overlaid) for all 12 methods querying in-house AD patient scRNA-seq and spatial transcriptomics against the Focused AD Atlas.
:::
:::{grid-item-card} Fig. 6c — 100M Atlas Neuron Retrieval
:link: fig6c
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig6/fig6c_100m_neuron_dist.png
:alt: Figure 6c: 100M Atlas Retrieved Cell-Type Proportions (Neuron)
```
Stacked horizontal bar charts showing the top-5 retrieved Cell Ontology annotations (plus Others) when querying in-house snRNA-seq and spatial Neuron cells against the Integrated 100M Atlas.
:::
:::{grid-item-card} Fig. 6e — Embedding Scaling Time
:link: fig6e
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig6/fig6e_embedding_time.png
:alt: Figure 6e: Foundation Model Embedding Scaling Time
```
Log-log scaling curves of embedding extraction runtime (mean ± SD across 5 replicates) from 10,000 to 50,000,000 cells across all 7 foundation models.
:::
:::{grid-item-card} Fig. 6f — 100M FAISS Build & Query
:link: fig6f
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig6/fig6f_faiss_100m_time.png
:alt: Figure 6f: 100M FAISS Index Building & Query Time
```
FAISS IVF-Flat index building time (dashed lines) and query time (solid lines) across `N_LIST ∈ {1024, 2048, 8192}` and `N_PROBE ∈ {16, 32, 64, 128}` (5 replicates each).
:::
:::{grid-item-card} Fig. 6g — Spatial Similarity (1M Atlas)
:link: fig6g
:link-type: doc
:class-body: thumb-card

*Requires raw `.h5ad` / upstream archive (standalone script & CLI documented inside).*

Spatial scatter map of `ADHC1` (`X5704ADHC`) colored by mean SCimilarity cosine similarity to healthy reference cells in the Focused AD Atlas, highlighting the low-similarity white-matter / pathology niche.
:::
:::{grid-item-card} Fig. 6h — Novel-Group DEG Volcano
:link: fig6h
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig6/fig6h_novel_volcano.png
:alt: Figure 6h: ADHC1 Novel-Group DEG Volcano Plot
```
Scanpy Wilcoxon rank-sum DEG volcano plot comparing the `ADHC1` low-similarity Novel Group against other tissue spots, highlighting all 14 upregulated AD/myelin/microglia genes (`HSP90AA1`, `BIN1`, `CRYAB`, `CLDND1`, `S100B`, `SOX8`, `CD74`, `WHRN`, `APP`, `PICALM`, `SCARB2`, `C10orf90`, `CLDN11`, `FBXO7`).
:::
:::{grid-item-card} Fig. 6i — Enriched Pathways
:link: fig6i
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/fig6/fig6i_novel_pathways.png
:alt: Figure 6i: ADHC1 Novel-Group Enriched Pathways
```
Hypergeometric pathway enrichment (`-log10 p-value`) of `ADHC1` Novel-Group DEGs across immune regulation, myeloid differentiation, microglia, oligodendrocyte, amyloid-beta binding, amyloid fibril formation, and p38 MAPK cascade pathways.
:::
:::{grid-item-card} Fig. 6j — Spatial Similarity (100M Atlas)
:link: fig6j
:link-type: doc
:class-body: thumb-card

*Requires raw `.h5ad` / upstream archive (standalone script & CLI documented inside).*

Spatial scatter map of `ADHC1` (`X5704ADHC`) colored by mean SCimilarity similarity retrieved from the Integrated 100M Atlas.
:::

::::

```{toctree}
:maxdepth: 1
:hidden:

fig6b
fig6c
fig6e
fig6f
fig6g
fig6h
fig6i
fig6j
```
