# Figure-by-Figure Reproducibility Hub

This page maps **every quantitative subpanel of Main Figures 1–6**, **every Supplementary Figure (S1–S57)**, and **every Revision Response Figure (R1–R10, S1–S4)** to its **standalone per-subpanel pure-Python plotting script**, bundled source data CSV, upstream computation pipeline, and runnable command.

:::{admonition} Zero-Prism, One-Script-Per-Subpanel Architecture
:class: tip
Every quantitative subpanel—including panels initially styled locally in GraphPad Prism (`Fig. 2b`, `Fig. 3b`, `Fig. 4c`, `Fig. 5a–b/f–h`, `Fig. 6b`)—now has its **own dedicated, standalone pure-Python (`matplotlib`) script** under `scripts/figures/fig{2,3,4,5,6}/` backed by verified intermediate CSV tables in `results/source_data/fig{2,3,4,5,6}/`. **22 of the 26 quantitative main-figure subpanels** plus **Response Figure R5** execute out-of-the-box in under 30 seconds with zero external downloads and zero proprietary software.
:::

---

## 30-Second Instant Verification (22 Bundled Main-Figure Subpanels + Fig. R5)

Run directly from the repository root using the bundled lightweight source data (`results/source_data/`):

```bash
# Reproduce all 22 bundled main-figure quantitative subpanels (Figs. 2, 3, 4, 5, 6)
bash scripts/figures/run_all_bundled_figures.sh

# Reproduce Revision Response Figure R5 (8-dataset Diversity vs standalone alpha-NDCG@50)
python r2_benchmarks/figures/figr5_minor4_diversity.py
```

Or run any single subpanel independently (every script accepts `--out <path>` and `--input` / `--data-dir` overrides):

```bash
python scripts/figures/fig2/fig2a_dataset_bars.py
python scripts/figures/fig3/fig3c_critical_difference.py
python scripts/figures/fig4/fig4d_wilcoxon_heatmap.py
python scripts/figures/fig5/fig5c_protocol_variance.py
python scripts/figures/fig6/fig6h_novel_volcano.py
```

---

## Main Figures: Subpanel-by-Subpanel Map (Figures 1–6)

### Figure 1 — Pipeline Overview & Dataset Catalog

| Subpanel | Content | Provenance | Verification / Source |
|---|---|---|---|
| **1a–1e** | Benchmarking workflow, retrieval paradigm, metrics & downstream overview | Conceptual schematic (Illustrator / BioRender) | N/A (illustration) |
| **1f** | 8 benchmark datasets summary table (including verified Limb-Embryo total `92,664`) | Verified from raw `.h5ad` metadata | `scripts/reproduce_benchmark.py`, `data/README.md` |

### Figure 2 — Overall Retrieval Benchmark (8 Datasets × 12 Methods)

| Subpanel | Content | Bundled Source Data | Standalone Subpanel Script | Runs Out-of-the-Box? |
|---|---|---|---|---|
| **2a** | Per-dataset Accuracy, Diversity, Fairness bars (2×4 grid, R2 post-fix) | `results/source_data/fig2/fig2_benchmark_8ds_12methods.csv` | `scripts/figures/fig2/fig2a_dataset_bars.py` | **Yes** (bundled CSV) |
| **2b** | Overall 8-dataset Accuracy, Diversity, Fairness boxplots (replaces Prism) | `results/source_data/fig2/fig2_benchmark_8ds_12methods.csv` | `scripts/figures/fig2/fig2b_overall_boxplots.py` | **Yes** (bundled CSV) |

*Upstream regeneration from raw `.h5ad` embeddings*: `scripts/reproduce_benchmark.py` (or `scripts/*_retrieval.sh` + `scripts/run_metric.sh`).

### Figure 3 — Downstream Marker Gene Recovery

| Subpanel | Content | Bundled Source Data / Inputs | Standalone Subpanel Script | Runs Out-of-the-Box? |
|---|---|---|---|---|
| **3a** | Marker recovery evaluation schematic | Conceptual schematic | N/A (illustration) | — |
| **3b** | Top-100 known-marker recall violin plot across 12 methods + Random (replaces Prism) | `results/source_data/fig3/fig3bc_top100_recall.csv` | `scripts/figures/fig3/fig3b_top100_recall.py` | **Yes** (bundled CSV) |
| **3c** | Critical difference (CD) diagram (pure-SciPy Friedman + Conover post-hoc) | `results/source_data/fig3/fig3bc_top100_recall.csv` | `scripts/figures/fig3/fig3c_critical_difference.py` | **Yes** (bundled CSV) |
| **3d** | Dual-triangle DEG overlap (lower) & Marker overlap (upper) JSS heatmap | `results/source_data/fig3/fig3d_{deg,marker}_overlap.csv` | `scripts/figures/fig3/fig3d_consistency_heatmap.py` | **Yes** (bundled CSV) |
| **3e** | Top-3 FM vs. VAE-TM DEG detection proportion across 8 marker genes | Per-cell-type `frequency/*.csv` from `DE_genes_plots.ipynb` | `scripts/figures/fig3/fig3e_deg_proportions.py` | Requires PBMC DEG archive |

*Upstream regeneration*: `downstream_analysis/deg_detection/Panel_benchmark_marker_{detection_accuracy,consistency}/run_all.sh` and `DE_genes_plots.ipynb`.

### Figure 4 — Novel Cell State Detection

| Subpanel | Content | Bundled Source Data | Standalone Subpanel Script | Runs Out-of-the-Box? |
|---|---|---|---|---|
| **4a–4b** | Multi-platform / multi-condition setup & Top-1 AUROC schematic | Conceptual schematics | N/A (illustration) | — |
| **4c** | 4-dataset horizontal AUROC boxplots (`PBMC`, `COVID`, `Pancreas`, `Ionocyte`; replaces Prism) | `results/source_data/fig4/fig4c_{PBMC,COVID,Pancreas,Ionocyte}_auroc.csv` | `scripts/figures/fig4/fig4c_auroc_benchmarks.py` | **Yes** (bundled CSVs) |
| **4d** | Dual-triangle Wilcoxon signed-rank arrow heatmap (`PBMC` lower-left, `Pancreas` upper-right) | `results/source_data/fig4/fig4d_{PBMC,Pancreas}_{p_raw,symbols}_matrix.csv` | `scripts/figures/fig4/fig4d_wilcoxon_heatmap.py` | **Yes** (bundled CSVs) |

*Upstream regeneration*: `downstream_analysis/novel_celltype_detection/Panel_quantitative_benchmark/*/run_precision_score.sh` and `Panel_statistical_testing/performance_test_heatmap_{pbmc,pancreas}.py`.

### Figure 5 — Challenges & Optimization Strategies

| Subpanel | Content | Bundled Source Data / Inputs | Standalone Subpanel Script | Runs Out-of-the-Box? |
|---|---|---|---|---|
| **5a** | Cell-count vs. MAP correlation violins (`--metric nDCG` companion included; replaces Prism) | `results/source_data/fig5/fig5a_abundance_{map,ndcg}_corr.csv` | `scripts/figures/fig5/fig5a_abundance_corr.py` | **Yes** (bundled CSV) |
| **5b** | Rare / Medium / Abundant TM vs. FM MAP violins with BH-FDR *q*-values (replaces Prism) | `results/source_data/fig5/fig5b_abundance_tertiles_{map,ndcg}.csv` | `scripts/figures/fig5/fig5b_abundance_tertiles.py` | **Yes** (bundled CSV) |
| **5c** | PBMC-Ding 9-protocol 3-column variance heatmap (`FM-TM Effect Size`, `Average Read`, `Retrieval Accuracy`) | `results/source_data/fig5/fig5c_protocol_variance.csv` | `scripts/figures/fig5/fig5c_protocol_variance.py` | **Yes** (bundled CSV) |
| **5d** | sci-Plex3 perturbation SCimilarity UMAP (top 10 drug conditions) | `sciplex3_pp_hvgenes_scFM_resplit.h5ad` + `sciplex3_scimilarity.npy` (Zenodo) | `scripts/figures/fig5/fig5d_sciplex_umap.py` | Requires Zenodo `.h5ad`/`.npy` |
| **5e** | Compress-Adapt & Fine-tuning strategy diagram | Conceptual schematic | N/A (illustration) | — |
| **5f** | Compress-Adapt (`Original`, `VAE-32/64/128`) Cell Type Accuracy bars (replaces Prism) | `results/source_data/fig5/fig5f_compress_adapt_acc.csv` | `scripts/figures/fig5/fig5f_compress_adapt_acc.py` | **Yes** (bundled CSV) |
| **5g** | Compress-Adapt Batch Diversity bars (replaces Prism) | `results/source_data/fig5/fig5g_compress_adapt_div.csv` | `scripts/figures/fig5/fig5g_compress_adapt_div.py` | **Yes** (bundled CSV) |
| **5h** | Compress-Adapt Retrieval Fairness (`1 - Gini`) bars (replaces Prism) | `results/source_data/fig5/fig5h_compress_adapt_fair.csv` | `scripts/figures/fig5/fig5h_compress_adapt_fair.py` | **Yes** (bundled CSV) |
| **5i** | scGPT fine-tuning 3D `(ECS, DAB, DSBN)` Retrieval Accuracy cube | `results/source_data/fig5/fig5i_scgpt_finetune_acc.csv` | `scripts/figures/fig5/fig5i_finetune_acc_3d.py` | **Yes** (bundled CSV) |
| **5j** | scGPT fine-tuning 3D `(ECS, DAB, DSBN)` Retrieval Diversity cube | `results/source_data/fig5/fig5j_scgpt_finetune_div.csv` | `scripts/figures/fig5/fig5j_finetune_div_3d.py` | **Yes** (bundled CSV) |
| **5k** | scGPT fine-tuning 3D `(ECS, DAB, DSBN)` Retrieval Fairness (`1 - Gini`) cube | `results/source_data/fig5/fig5k_scgpt_finetune_fair_gini.csv` | `scripts/figures/fig5/fig5k_finetune_fair_3d.py` | **Yes** (bundled CSV) |

*Upstream regeneration*: `model_inference/FM_scvi/run_FM_scVI.py` (5f–h) and `model_inference/scgpt_finetune/run_gpt_ft.py` (5i–k).

### Figure 6 — Real-World Integrated AD Atlas & 100M-Cell Scalability

| Subpanel | Content | Bundled Source Data / Inputs | Standalone Subpanel Script | Runs Out-of-the-Box? |
|---|---|---|---|---|
| **6a, 6d, 6k** | AD atlas overview, 100M search pipeline, practitioner decision guide | Conceptual schematics | N/A (illustration) | — |
| **6b** | Focused AD Atlas accuracy bars + 5-metric dots on in-house scRNA-seq & ST (replaces Prism) | `results/source_data/fig6/fig6b_inhouse_{sc,st}_acc.csv` | `scripts/figures/fig6/fig6b_inhouse_accuracy.py` | **Yes** (bundled CSVs) |
| **6c** | 100M Atlas retrieved cell-type proportions for `Neuron` queries (scRNA-seq & ST) | `results/source_data/fig6/fig6c_100m_neuron_{sc,st}.csv` | `scripts/figures/fig6/fig6c_100m_neuron_dist.py` | **Yes** (bundled CSVs) |
| **6e** | Log-log embedding extraction time (`10K–50M` cells × 7 FMs, 5 replicates) | `results/source_data/fig6/fig6e_embedding_time_scale.csv` | `scripts/figures/fig6/fig6e_embedding_time.py` | **Yes** (bundled CSV) |
| **6f** | 100M FAISS `N_LIST × N_PROBE` index building & query timing | `results/source_data/fig6/fig6f_faiss_build_search_time.csv` | `scripts/figures/fig6/fig6f_faiss_100m_time.py` | **Yes** (bundled CSV) |
| **6g** | `ADHC1` (`X5704ADHC`) SCimilarity spatial similarity map vs. Focused AD Atlas | `X5704ADHC.h5ad` + Focused AD embeddings (Zenodo) or `--coords-csv` | `scripts/figures/fig6/fig6g_spatial_sim_1m.py` | Requires Zenodo `.h5ad`/`.npy` |
| **6h** | `ADHC1` Novel Group vs. Other Wilcoxon DEG volcano plot (14 highlighted AD genes) | `results/source_data/fig6/fig6h_novel_group_deg.csv` (or `--h5ad` recompute) | `scripts/figures/fig6/fig6h_novel_volcano.py` | **Yes** (bundled CSV) |
| **6i** | `ADHC1` Novel Group hypergeometric enriched pathways (`-log10 p-value`) | `results/source_data/fig6/fig6i_hypergeometric_scimilarity.csv` | `scripts/figures/fig6/fig6i_novel_pathways.py` | **Yes** (bundled CSV) |
| **6j** | `ADHC1` (`X5704ADHC`) SCimilarity spatial similarity map vs. Integrated 100M Atlas | `X5704ADHC.h5ad` + `retrieval_output_50m.npy` (Zenodo) or `--coords-csv` | `scripts/figures/fig6/fig6j_spatial_sim_100m.py` | Requires Zenodo `.h5ad`/`.npy` |

---

## Supplementary Figures (S1–S57)

| Supplementary Figures | Related Main Fig. | Description | Primary Scripts / Notebooks |
|---|---|---|---|
| **Supp. Figs. 1–3** | Fig. 2 | All 21 individual metrics across Cross-Platform (S1), Cross-Species (S2), and Cross-Technology (S3) datasets | `scripts/reproduce_benchmark.py`, `scripts/*_retrieval.sh`, `scripts/run_metric.sh` |
| **Supp. Figs. 4–6** | Fig. 2 | Accuracy metric Spearman correlations (S4) and correctness vs. batch-diversity / conditional-entropy scatter plots (S5–S6) | `quantitative_metrics/metrics.py`, `results/source_data/fig2/fig2_benchmark_8ds_12methods.csv` |
| **Supp. Figs. 7–9** | Fig. 2 | Pairwise query–reference platform matrices on PBMC-Ding and Pancreas (model-averaged S7; per-method S8–S9) | `scripts/{PBMC-Ding,Pancreas}_retrieval.sh`, `quantitative_metrics/calulate_metrics_{PBMC-Ding,Pancreas}.py` |
| **Supp. Fig. 10** | Fig. 2 | FAISS IVF hyperparameter ablation (`n_centroids` × `n_probe` on SCimilarity) | `downstream_analysis/ablation_study/ablation_study.py`, `umap_and_abl.ipynb` |
| **Supp. Figs. 11–13** | Fig. 2 | Sensitivity to neighbor count $K \in \{10, 20, 30, 50, 100\}$ on PBMC-Ding (S11), Arterial-Aorta (S12), and Cerebellum-dev (S13) | `scripts/reproduce_benchmark.py --k {10,20,30,50,100}` |
| **Supp. Fig. 14** | Fig. 2 | Robustness to fixed-representation downstream classifiers (Logistic Regression, MLP, Nearest Class Prototype) | `r2_benchmarks/` / `retrieval/main.py` embeddings + scikit-learn classifiers |
| **Supp. Figs. 15–22** | Fig. 3 | Limited query pool / diversity (S15), adaptive neighborhoods (S16–S17), Top-$K$ recall curves & complementary metrics (S18–S21), DEG detection proportions (S22) | `downstream_analysis/deg_detection/Panel_benchmark_marker_detection_accuracy/{run_all.sh,DE_genes_plots.ipynb}`, `scripts/figures/fig3/` |
| **Supp. Figs. 23–29** | Fig. 4 | Novel-cell $K$ tuning (S23), Ionocyte similarity distributions & UMAPs (S24–S26), fixed-ratio threshold sweeps (S27), local-window adaptive thresholding (S28–S29) | `downstream_analysis/novel_celltype_detection/{Panel_quantitative_benchmark/*,adaptive_threshold.py,novelcell_plots.ipynb}`, `r2_benchmarks/run_window_sensitivity.py` |
| **Supp. Figs. 30–33** | Fig. 5 | Cell-type abundance correlation & tertiles (S30–S31), sequencing protocol effect sizes & coverage across PBMC-Ding (S32–S33) | `scripts/figures/fig5/{fig5a_abundance_corr,fig5b_abundance_tertiles,fig5c_protocol_variance}.py` |
| **Supp. Figs. 34–38** | Fig. 5 | Perturbation retrieval on sci-Plex & PBMC drug datasets (S34), sci-Plex UMAPs across 11 models (S35–S37), FM embedding dimensions (S38) | `scripts/figures/fig5/fig5d_sciplex_umap.py`, `retrieval/main.py` |
| **Supp. Figs. 39–48** | Fig. 6 | In-house scRNA/ST metrics (S39–S40), ground-truth vs. predicted UMAPs (S41–S42), 100M atlas cell-type/tissue/Cell Ontology mappings (S43–S48) | `in_house_data/Panel_umap/{plot_sc,plot_st}.py`, `scripts/figures/fig6/{fig6b_inhouse_accuracy,fig6c_100m_neuron_dist}.py` |
| **Supp. Figs. 49–57** | Fig. 6 | Traditional-method scalability (S49), `ADHC1` & `GSE220442` spatial similarity & low-similarity maps (S50–S54, S57), per-model DEG volcanos & pathways (S55–S56) | `scripts/figures/fig6/{fig6g_spatial_sim_1m,fig6h_novel_volcano,fig6i_novel_pathways,fig6j_spatial_sim_100m}.py`, `r2_benchmarks/run_ad_public_validation.py` |

---

## Revision Response Figures (R1–R10) & Supplementary Galleries (S1–S4)

Every revision response figure is **100% pure Python** and maps 1-to-1 to a single reviewer comment:

| Response Figure | Reviewer Comment | Description | Reproducible Computation & Plotting Scripts | Expected Outputs |
|---|---|---|---|---|
| **Fig. R1** | R1 Major #1 | 5-regime end-to-end annotation benchmark (11 workflows × 5 regimes incl. 500k Tabula Sapiens → 6×2026 cohorts), Pareto scaling frontier, and Arterial-Aorta fine-tuning overfitting diagnostic | `r2_benchmarks/large_atlas_and_gfv1/{build_large_multiorgan_atlas,run_large_atlas_all11,run_gf_v1_all4_and_ablation,build_end2end_v3_and_plot_figr1}.py` | `end2end_master_v3_5regimes.csv`, `FigR1_end2end_annotation.{pdf,png}` |
| **Fig. R2** | R1 Major #2 | Updated Main Figure 2 benchmark across all 8 datasets & 12 methods after fixing all 16 affected traditional-method pairs | `scripts/reproduce_benchmark.py`, `scripts/figures/fig2/{fig2a_dataset_bars,fig2b_overall_boxplots}.py` | `fig2a_dataset_bars.pdf`, `fig2b_overall_boxplots.pdf` |
| **Fig. R3** | R1 Major #2 | Embedding-space & confusion-matrix diagnosis of verified bug-free failures (8 panels `a–h`: Pancreas SCimilarity vs. frozen Geneformer UMAPs + confusion matrix; Arterial-RCA reference-projected UMAPs for scFoundation, raw-count LDVAE, and PCA; shared-gene UMI depth & Top-50 vote collapse) | `r2_benchmarks/figures/compute_major2_umaps.py`, `r2_benchmarks/figures/figr3_major2_diagnostics.py` | `FigR3_major2_diagnostics.pdf` |
| **Fig. R4** | R1 Major #3 | MERFISH 291-gene three-factor decomposition control (asymmetric full-gene vs. symmetric 291-gene reference across 6 models + `ADHC1` spatial maps) | `r2_benchmarks/run_gpu0_merfish_and_scanvi.py`, `r2_benchmarks/large_atlas_and_gfv1/run_merfish_gf_v1.py`, `r2_benchmarks/figures/plot_figr4_merfish_decomposition.py` | `merfish_295_control_results_v5_complete.csv`, `FigR3_merfish_295_decomposition.{pdf,png}` |
| **Fig. R5** | R1 Minor #4 | Composite retrieval diversity vs. standalone relevance-aware $\alpha$-NDCG@50 across all 12 methods and all 8 individual benchmark datasets (2×4 grid) | `r2_benchmarks/figures/figr5_minor4_diversity.py` (reads bundled `results/source_data/major2/fig2_benchmark_8ds_12methods.csv`) | `FigR_minor4_diversity_andcg.pdf` |
| **Fig. R6** | R1 Minor #5 | Model-averaged pairwise query–reference platform accuracy matrices for PBMC-Ding and Pancreas (reproduced from Supp. Fig. 7 alongside reference size & cell-type coverage tables) | `scripts/{PBMC-Ding,Pancreas}_retrieval.sh`, `quantitative_metrics/calulate_metrics_{PBMC-Ding,Pancreas}.py` | `Fig_Supp7_pairwise_platforms.pdf` |
| **Figs. R7 & R8** | R3 #2 | 125-section public AD spatial validation (`GSE220442` MTG 6 slices, `GSE233208` PFC 39 slices / 39 donors, `GSE233208` 5xFAD 80 longitudinal slices) with slice-clustered OLS & within-layer PIG/DAM coupling | `r2_benchmarks/run_ad_public_validation.py`, `r2_benchmarks/run_cpu_fixes_major2_ad.py`, `r2_benchmarks/figures/plot_figr7_r8_ad_125slices.py` | `FigR5_ad_dataset_expansion.{pdf,png}`, `FigR6_ad_orthogonal_validation.{pdf,png}` |
| **Fig. R9 & Fig. S4** | R3 #2 | Direct physical protein-pathology validation on 10 human ITC Visium-SPG AD sections (on-slide anti-A$\beta$ & anti-pTau IF + DAPI + cell2location) across 4 FMs | `r2_benchmarks/eval_visium_spg_ad_all4.py`, `r2_benchmarks/figures/plot_figr9_s4_ad_visium_spg.py` | `FigR8_ad_physical_if.{pdf,png}`, `FigS4_itc_all10_slices.{pdf,png}` |
| **Fig. R10** | R3 #2 | Cross-architecture multi-model AD robustness (`SCimilarity`, `CellPLM`, `Geneformer-12L-30M`, `scGPT`) across all 125 Visium sections (352,993 spots) & spot-depth confounding diagnostic | `r2_benchmarks/extract_scgpt_embs.py`, `extract_cellplm_and_gf_embs.py`, `run_1m_gpu_retrieval.py`, `eval_multimodel_125slices.py`, `plot_figr7_ad_multimodel_nature.py` | `multimodel_ad_summary.json`, `FigR7_ad_multimodel_robustness.{pdf,png}` |
| **Figs. S1–S3** | R3 #2 | Complete spatial galleries covering all 39 human PFC slices (S1) and all 80 mouse 5xFAD slices at 4, 6, 8, and 12 months (S2–S3) | `r2_benchmarks/plot_supp_ad_125_galleries.py` | `FigS1_pfc_all39_slices.pdf`, `FigS2_mouse_4mo_6mo_all40.pdf`, `FigS3_mouse_8mo_12mo_all40.pdf` |
