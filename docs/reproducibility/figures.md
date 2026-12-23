# Reproducing Manuscript Figures

Every quantitative figure in SCRetrieval has both an **end-to-end figure runner script** (`scripts/reproduce/reproduce_fig*.sh`) and **standalone per-subpanel pure-Python scripts** (`scripts/figures/fig2/`–`fig6/`). No proprietary software (such as GraphPad Prism) is required.

To regenerate all **22 bundled main-figure subpanels** at once (~25 seconds, zero external downloads):

```bash
bash scripts/reproduce/reproduce_all.sh --mode fast --out-dir ./results/figures
```

Below are step-by-step runnable recipes for each manuscript figure. *(Conceptual workflow illustrations—Panels 1a–e, 3a, 4a–b, 5e, 6a, 6d, and 6k—are static schematics; Panel 1f dataset statistics are verified directly by `scripts/reproduce_benchmark.py`.)*

---

## Figure 2 — Core Retrieval Benchmark (8 Datasets × 12 Methods)

Compares all 12 search engines across 8 cross-platform, cross-species, and cross-technology datasets on composite Retrieval Accuracy, Diversity, and Fairness (**2a**: per-dataset bars; **2b**: 8-dataset summary boxplots).

::::{tab-set}

:::{tab-item} One-Command Runner
```bash
# Fast mode: render Fig. 2a & 2b directly from bundled source data (~3s)
bash scripts/reproduce/reproduce_fig2.sh --mode fast

# Full end-to-end mode: recompute FAISS retrieval + 21 metrics from data/, then plot Fig. 2a & 2b
bash scripts/reproduce/reproduce_fig2.sh --mode full --data-dir ./data --out-dir ./results/figures
```
:::

:::{tab-item} Individual Subpanel Scripts
```bash
# Fig. 2a — Per-dataset Accuracy, Diversity, and Fairness bars (2x4 grid)
python scripts/figures/fig2/fig2a_dataset_bars.py \
  --input results/source_data/fig2/fig2_benchmark_8ds_12methods.csv \
  --out results/figures/fig2/fig2a_dataset_bars.pdf

# Fig. 2b — Overall 8-dataset Accuracy, Diversity, and Fairness boxplots
python scripts/figures/fig2/fig2b_overall_boxplots.py \
  --input results/source_data/fig2/fig2_benchmark_8ds_12methods.csv \
  --out results/figures/fig2/fig2b_overall_boxplots.pdf
```
:::

::::

---

## Figure 3 — Downstream Marker Gene Recovery

Evaluates how accurately retrieved pseudo-replicate neighborhoods recover known cell-type markers (**3b**: Top-100 recall violins; **3c**: Friedman + Conover critical difference diagram; **3d**: dual-triangle DEG & marker Jaccard consistency heatmap; **3e**: Top-3 FM vs. VAE-TM gene detection proportions).

::::{tab-set}

:::{tab-item} One-Command Runner
```bash
# Fast mode: render Fig. 3b, 3c, and 3d from bundled PBMC marker benchmark CSVs (~3s)
bash scripts/reproduce/reproduce_fig3.sh --mode fast

# Full end-to-end mode: recompute PBMC marker accuracy & JSS overlap matrices, then plot 3b–3e
bash scripts/reproduce/reproduce_fig3.sh --mode full --out-dir ./results/figures
```
:::

:::{tab-item} Individual Subpanel Scripts
```bash
# Fig. 3b — Top-100 known-marker recall violins (12 methods + Random)
python scripts/figures/fig3/fig3b_top100_recall.py

# Fig. 3c — Critical difference diagram (pure-SciPy Friedman + Conover post-hoc)
python scripts/figures/fig3/fig3c_critical_difference.py

# Fig. 3d — Dual-triangle DEG (lower) & Marker (upper) overlap heatmap
python scripts/figures/fig3/fig3d_consistency_heatmap.py

# Fig. 3e — Top-3 FMs vs. VAE-based TMs DEG proportion bars (requires PBMC frequency CSVs)
python scripts/figures/fig3/fig3e_deg_proportions.py \
  --freq-dir downstream_analysis/deg_detection/Panel_benchmark_marker_detection_accuracy/frequency
```
:::

::::

---

## Figure 4 — Novel Cell State Detection

Benchmarks out-of-distribution novel cell state detection via Top-1 similarity scores across 4 cohorts (**4c**: PBMC, COVID, Pancreas, Ionocyte AUROC boxplots; **4d**: PBMC & Pancreas paired Wilcoxon signed-rank arrow heatmap).

::::{tab-set}

:::{tab-item} One-Command Runner
```bash
# Fast mode: render Fig. 4c and 4d directly from bundled AUROC & Wilcoxon matrices (~3s)
bash scripts/reproduce/reproduce_fig4.sh --mode fast

# Full end-to-end mode: recompute AUROC benchmarks & Wilcoxon tests from downstream_output/, then plot
bash scripts/reproduce/reproduce_fig4.sh --mode full --out-dir ./results/figures
```
:::

:::{tab-item} Individual Subpanel Scripts
```bash
# Fig. 4c — 4-dataset horizontal AUROC boxplots (PBMC, COVID, Pancreas, Ionocyte)
python scripts/figures/fig4/fig4c_auroc_benchmarks.py

# Fig. 4d — Dual-triangle Wilcoxon signed-rank arrow heatmap (PBMC & Pancreas)
python scripts/figures/fig4/fig4d_wilcoxon_heatmap.py
```
:::

::::

---

## Figure 5 — Retrieval Challenges & Optimization Strategies

Diagnoses rare-cell, protocol, and perturbation challenges (**5a–5d**) and evaluates Compress-Adapt VAE compression (**5f–5h**) alongside multi-objective scGPT fine-tuning (**5i–5k**).

::::{tab-set}

:::{tab-item} One-Command Runner
```bash
# Fast mode: render all 9 bundled subpanels (5a, 5b, 5c, 5f–5h, 5i–5k) (~8s)
bash scripts/reproduce/reproduce_fig5.sh --mode fast

# Full end-to-end mode: run FM+scVI Compress-Adapt & scGPT fine-tuning, sci-Plex3 UMAP (5d), and plot all panels
bash scripts/reproduce/reproduce_fig5.sh --mode full --data-dir ./data --out-dir ./results/figures
```
:::

:::{tab-item} Individual Subpanel Scripts
```bash
# Challenges: Rare cell types (5a, 5b) & PBMC protocol variance (5c)
python scripts/figures/fig5/fig5a_abundance_corr.py           # add --metric nDCG for nDCG variant
python scripts/figures/fig5/fig5b_abundance_tertiles.py       # add --metric nDCG for nDCG variant
python scripts/figures/fig5/fig5c_protocol_variance.py

# Challenges: sci-Plex3 perturbation UMAP (5d; requires sci-Plex3 .h5ad + .npy in data/)
python scripts/figures/fig5/fig5d_sciplex_umap.py \
  --h5ad data/sciplex3_pp_hvgenes_scFM_resplit.h5ad \
  --embeddings data/sciplex3_scimilarity.npy

# Optimization: Compress-Adapt VAE-32/64/128 (5f accuracy, 5g diversity, 5h fairness)
python scripts/figures/fig5/fig5f_compress_adapt_acc.py
python scripts/figures/fig5/fig5g_compress_adapt_div.py
python scripts/figures/fig5/fig5h_compress_adapt_fair.py

# Optimization: scGPT 3D fine-tuning objective cubes (5i accuracy, 5j diversity, 5k fairness)
python scripts/figures/fig5/fig5i_finetune_acc_3d.py
python scripts/figures/fig5/fig5j_finetune_div_3d.py
python scripts/figures/fig5/fig5k_finetune_fair_3d.py
```
:::

::::

---

## Figure 6 — Integrated AD Atlas, 100M-Cell Scalability & Spatial Novelty

Demonstrates real-world Alzheimer's Disease patient retrieval on both the Focused AD Atlas (1M cells) and an Integrated 100M Atlas (**6b**: scRNA & ST accuracy; **6c**: 100M Neuron proportions; **6e–6f**: embedding & FAISS timing; **6g, 6j**: spatial similarity maps; **6h–6i**: novel-group DEG volcano & enriched pathways).

::::{tab-set}

:::{tab-item} One-Command Runner
```bash
# Fast mode: render all 6 bundled subpanels (6b, 6c, 6e, 6f, 6h, 6i) (~6s)
bash scripts/reproduce/reproduce_fig6.sh --mode fast

# Full end-to-end mode: also render ADHC1 spatial similarity maps (6g, 6j) from shared_data/
bash scripts/reproduce/reproduce_fig6.sh --mode full --shared-dir ./in_house_data/shared_data
```
:::

:::{tab-item} Individual Subpanel Scripts
```bash
# Focused AD Atlas accuracy (6b) & 100M Atlas Neuron retrieval breakdown (6c)
python scripts/figures/fig6/fig6b_inhouse_accuracy.py
python scripts/figures/fig6/fig6c_100m_neuron_dist.py

# Scalability: FM embedding scaling (6e) & 100M FAISS IVF build/query timing (6f)
python scripts/figures/fig6/fig6e_embedding_time.py
python scripts/figures/fig6/fig6f_faiss_100m_time.py

# Spatial novelty characterization: ADHC1 DEG volcano (6h) & enriched pathways (6i)
python scripts/figures/fig6/fig6h_novel_volcano.py
python scripts/figures/fig6/fig6i_novel_pathways.py

# Spatial similarity maps on Focused AD Atlas (6g) & 100M Atlas (6j; requires spatial archive)
python scripts/figures/fig6/fig6g_spatial_sim_1m.py --coords-csv path/to/adhc1_sim_1m.csv
python scripts/figures/fig6/fig6j_spatial_sim_100m.py --coords-csv path/to/adhc1_sim_100m.csv
```
:::

::::

---

:::{dropdown} Supplementary Figures (S1–S57) Script Pointers
- **S1–S14 (Core Benchmark Sensitivity & Metrics)**: Regenerate all 21 metrics and $K \in \{10, 20, 30, 50, 100\}$ sweeps via `scripts/reproduce_benchmark.py --k <K>`; run FAISS hyperparameter ablation (S10) via `python downstream_analysis/ablation_study/ablation_study.py`.
- **S15–S22 (Marker Recovery Sensitivity)**: Run `downstream_analysis/deg_detection/Panel_benchmark_marker_detection_accuracy/run_all.sh` and `DE_genes_plots.ipynb`.
- **S23–S29 (Novel Cell Detection & Adaptive Window)**: Run `downstream_analysis/novel_celltype_detection/Panel_quantitative_benchmark/*/run_precision_score.sh`, `adaptive_threshold.py`, and `python r2_benchmarks/run_window_sensitivity.py`.
- **S30–S38 (Abundance, Protocol & Perturbation Controls)**: Use `scripts/figures/fig5/fig5a_abundance_corr.py --metric nDCG`, `fig5b_abundance_tertiles.py --metric nDCG`, and `fig5d_sciplex_umap.py --color-by pathway`.
- **S39–S57 (AD Atlas UMAPs, 100M Mappings & Spatial Validation)**: Use `in_house_data/Panel_umap/{plot_sc,plot_st}.py`, `in_house_data/Panel_sim/st_scatter_map*.py`, and the public AD spatial scripts in [Extended Validations](r2_validations.md).
:::
