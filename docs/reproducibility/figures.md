# Figure Gallery Overview

Every quantitative figure in SCRetrieval is organized into a **figure-level page** and **individual per-subpanel pages** in the left navigation tree. Each subpanel page shows the **actual figure rendered by our standalone pure-Python script**, the **one-line command to reproduce it**, a **live preview of its bundled source CSV**, and the **full Python plotting script**.

To reproduce all **23 bundled main-figure subpanels**, **32 end-to-end Supplementary Figures** (including all R2-updated & new validations, S15–S19 marker-recovery analyses, and S23, S27–S29 & extended novel-cell benchmarks), and the 8-dataset diversity control in a single command (~50 seconds, zero external downloads):

```bash
bash scripts/reproduce/reproduce_all.sh --mode fast --out-dir ./results/figures
```

---

## Browse by Manuscript Figure

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Figure 2 — Core Retrieval Benchmark
:link: figure2/index
:link-type: doc
:class-body: thumb-card

```{image} ../_static/reproduced/fig2/fig2b_overall_boxplots.png
:alt: Figure 2b preview
```
Per-dataset performance bars (**2a**) and 8-dataset overall boxplots (**2b**) across 12 search engines.
:::

:::{grid-item-card} Figure 3 — Marker Gene Recovery
:link: figure3/index
:link-type: doc
:class-body: thumb-card

```{image} ../_static/reproduced/fig3/fig3b_top100_recall.png
:alt: Figure 3b preview
```
Top-100 recall violins (**3b**), critical difference diagram (**3c**), DEG/Marker JSS heatmap (**3d**), and DEG proportions (**3e**).
:::

:::{grid-item-card} Figure 4 — Novel Cell State Detection
:link: figure4/index
:link-type: doc
:class-body: thumb-card

```{image} ../_static/reproduced/fig4/fig4d_wilcoxon_heatmap.png
:alt: Figure 4d preview
```
4-dataset AUROC benchmarks (**4c**) and paired Wilcoxon signed-rank arrow heatmap (**4d**).
:::

:::{grid-item-card} Figure 5 — Challenges & Optimization
:link: figure5/index
:link-type: doc
:class-body: thumb-card

```{image} ../_static/reproduced/fig5/fig5c_protocol_variance.png
:alt: Figure 5c preview
```
Abundance bias (**5a–5b**), protocol variance (**5c**), sci-Plex3 (**5d**), Compress-Adapt (**5f–5h**), and scGPT 3D fine-tuning (**5i–5k**).
:::

:::{grid-item-card} Figure 6 — AD Atlas & 100M Scalability
:link: figure6/index
:link-type: doc
:class-body: thumb-card

```{image} ../_static/reproduced/fig6/fig6h_novel_volcano.png
:alt: Figure 6h preview
```
Focused AD accuracy (**6b**), 100M Neuron retrieval (**6c**), scaling curves (**6e–6f**), spatial maps (**6g, 6j**), volcano (**6h**), and pathways (**6i**).
:::

:::{grid-item-card} Supplementary Figures (SF01–SF70)
:link: supplementary/index
:link-type: doc
:class-body: thumb-card

```{image} ../_static/reproduced/supp/supp_s2_all_metrics.png
:alt: Supplementary Figures preview
```
All R2-updated, marker-sensitivity, and novel-cell Supplementary Figures (**S1–S6, S11–S21, S23, S27–S33, S39–S40**), new R2 validations, and the full SF01–SF70 (legacy S1–S58) reproducibility manifest.
:::

:::{grid-item-card} Extended Validations
:link: r2_validations
:link-type: doc
:class-body: thumb-card

```{image} ../_static/reproduced/extended/diversity_vs_alpha_ndcg_8ds.png
:alt: Diversity decomposition preview
```
Diversity vs. $\alpha$-NDCG@50 decomposition, 500k multi-organ annotation, MERFISH 291-gene control, and 135-section AD validation.
:::

::::

*(Conceptual schematics—Panels 1a–e, 3a, 4a–b, 5e, 6a, 6d, and 6k—are static illustrations; Panel 1f dataset sizes are verified automatically by `scripts/reproduce_benchmark.py`.)*

---

:::{dropdown} Supplementary Figures (SF01–SF70 / Legacy S1–S58) Script Pointers
- **S1–S14 (Core Benchmark Sensitivity & Metrics)**: Run `scripts/reproduce_benchmark.py --k <K>` for $K \in \{10, 20, 30, 50, 100\}$; run FAISS IVF ablation (S10) via `python downstream_analysis/ablation_study/ablation_study.py`.
- **S15–S22 (Marker Recovery Sensitivity)**: Run `downstream_analysis/deg_detection/Panel_benchmark_marker_detection_accuracy/run_all.sh` and `DE_genes_plots.ipynb`.
- **S23–S29 (Novel Cell Detection & Adaptive Window)**: Run `downstream_analysis/novel_celltype_detection/Panel_quantitative_benchmark/*/run_precision_score.sh`, `adaptive_threshold.py`, and `python r2_benchmarks/run_window_sensitivity.py`.
- **S30–S38 (Abundance, Protocol & Perturbation Controls)**: Run `scripts/figures/fig5/fig5a_abundance_corr.py --metric nDCG`, `fig5b_abundance_tertiles.py --metric nDCG`, and `fig5d_sciplex_umap.py --color-by pathway`.
- **S39–S57 (AD Atlas UMAPs, 100M Mappings & Spatial Validation)**: Run `in_house_data/Panel_umap/{plot_sc,plot_st}.py`, `in_house_data/Panel_sim/st_scatter_map*.py`, and the public AD spatial scripts in [Extended Validations](r2_validations.md).
:::
