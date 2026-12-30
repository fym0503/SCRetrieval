# Supplementary Figures (Manuscript R2 SF01–SF70; Legacy R1 S1–S58)

This section provides one-command pure-Python reproduction for **32 end-to-end Supplementary Figures**—including every R2-updated benchmark figure, all R2 validation figures, Supplementary Figures S15–S19 (marker recovery sensitivity), and Supplementary Figures S23, S27–S29 & extended leave-one-type-out novel-cell benchmarks—alongside a complete **Round-2 Supplementary Figure Concordance Table (`SF01–SF70`)** mapping the final manuscript Supplementary Figure numbers to legacy R1 script/doc IDs (`S1–S58` & R2 validation IDs). Every page below provides **both** the Fast-Track plotting script **and** the complete upstream raw-data-to-CSV generation CLI + expandable source code.

## One-Command Supplementary Runner

```bash
bash scripts/reproduce/reproduce_supp.sh --out-dir ./results/figures
```

---

## Interactive Gallery (R2-Updated & R2-New Supplementary Figures)

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} S1–S3 — Full 21-Metric Heatmaps
:link: supp_s01_s03
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s2_all_metrics.png
:alt: S1–S3 — Full 21-Metric Heatmaps
```
All 5 accuracy metrics, 2 batch-diversity metrics, and 14 fairness (1 − Gini) metrics across Cross-Platform (S1), Cross-Species (S2, R2 post-fix), and Cross-Technology (S3, R2 post-fix).
:::
:::{grid-item-card} S4 — 5-Metric Spearman Correlations
:link: supp_s04
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s04_metric_correlations.png
:alt: S4 — 5-Metric Spearman Correlations
```
Spearman rank correlations across all 12 methods among VoteAcc, AvgAcc, MAP, nDCG, MRR, and the Accuracy Composite across all 8 core benchmarks after R2 bug fixes.
:::
:::{grid-item-card} S5–S6 — Correctness vs. Diversity
:link: supp_s05_s06
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s6_correctness_diversity.png
:alt: S5–S6 — Correctness vs. Diversity
```
AvgAcc@50 vs. Unconditional Normalized Batch Entropy colored by Conditional Normalized Entropy (left) and α-NDCG@50 (right) across PBMC, Pancreas, Tabula, Muscle (S5) and Cerebellum, Aorta, RCA, Limb (S6) after R2 bug fixes.
:::
:::{grid-item-card} S11–S13 — Depth K Sensitivity
:link: supp_s11_s13
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s13_cerebellum_k_sensitivity.png
:alt: S11–S13 — Depth K Sensitivity
```
Sensitivity of Retrieval Accuracy, Diversity, and Fairness to K ∈ {10, 20, 30, 50, 100} on PBMC-Ding (S11), Arterial-Aorta (S12, R2 post-fix), and Cerebellum-dev (S13, R2 post-fix).
:::
:::{grid-item-card} S14 — Downstream Classifiers
:link: supp_s14
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s14_downstream_classifiers.png
:alt: S14 — Downstream Classifiers
```
Comparison of FAISS Top-50 Vote, Multinomial Logistic Regression, MLP, and Nearest-Class-Prototype across PBMC-Ding, Arterial-Aorta (R2 post-fix), and Cerebellum-dev (R2 post-fix).
:::
:::{grid-item-card} S15 — Limited Query Marker Recovery
:link: supp_s15
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s15af_query_size.png
:alt: S15 — Limited Query Marker Recovery
```
Fixed Top-50 reference retrieval vs. query-pool Leiden clustering (resolution=1.0) across query sizes N ∈ {5..200} (a–f) and 1–4 cell types (g–l) on PBMC-Ding and Pancreas (11 models).
:::
:::{grid-item-card} S16 — Adaptive Rare-Cell Markers
:link: supp_s16
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s16bcd_adaptive_examples.png
:alt: S16 — Adaptive Rare-Cell Markers
```
Pancreas reference composition (a), SCimilarity rare-cell similarity curves with label-free local-window (w=10) boundaries (b–d), and 12-model rare-type Recall/Precision/F1 (e–g).
:::
:::{grid-item-card} S17 — Common-Cell Fixed vs. Adaptive
:link: supp_s17
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s17af_common_curves.png
:alt: S17 — Common-Cell Fixed vs. Adaptive
```
Fixed K ∈ {50..2000} vs. Adaptive-1000 (w=10) recall across 6 common Pancreas cell types (a–f) and Top-K AvgAcc vs. Marker Recall Spearman correlations (g–l).
:::
:::{grid-item-card} S18–S19 — PBMC Top-K (100–300) Metrics
:link: supp_s18_s19
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s18a_topk_curves.png
:alt: S18–S19 — PBMC Top-K (100–300) Metrics
```
PBMC-Ding Top-K Recall curves (S18a), ranked violins (S18b), complementary Precision & F1 violins (S19), and pairwise Spearman rank-correlation heatmaps across K = 100–300.
:::
:::{grid-item-card} S20–S21 — Multi-Dataset Markers
:link: supp_s20_s21
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s21_accuracy_marker_correlation.png
:alt: S20–S21 — Multi-Dataset Markers
```
CellMarker 2.0 Top-100 marker recall across Pancreas, Arterial-RCA, Arterial-Aorta, and Limb-Embryo (S20) and retrieval-accuracy vs. marker-recovery correlations (S21) using R2 post-fix retrieval results.
:::
:::{grid-item-card} S23 — Novel-Cell Top-K Sensitivity
:link: supp_s23
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s23_novel_topk_auroc.png
:alt: S23 — Novel-Cell Top-K Sensitivity
```
Top-K (K = 1..30) AUROC curves across PBMC-Ding, Pancreas, Ionocyte, and COVID-19 with corrected CellFishing.jl distance polarity.
:::
:::{grid-item-card} S27 — Fixed Threshold Sensitivity
:link: supp_s27
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s27_novel_fixed_ratios.png
:alt: S27 — Fixed Threshold Sensitivity
```
F1 score, Recall, and Precision across 5%–30% fixed similarity-percentile cutoffs across COVID-19, Pancreas, PBMC-Ding, and Ionocyte.
:::
:::{grid-item-card} S28–S29 — Adaptive vs. Fixed 10%
:link: supp_s28_s29
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s29_adaptive_delta.png
:alt: S28–S29 — Adaptive vs. Fixed 10%
```
SCimilarity case studies (S28) and 12-model percentage-point changes (S29) comparing local-window adaptive thresholding with the fixed 10% rule across 1,620 experiments.
:::
:::{grid-item-card} Extended Novel-Cell (3 Datasets)
:link: supp_r19_novel_ext
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_r19_novel_extension_3ds.png
:alt: Extended Novel-Cell (3 Datasets)
```
Leave-one-cell-type-out novel-cell AUROC across Arterial-Aorta, Arterial-RCA, and Muscle-Aging (360 experiments across 12 methods).
:::
:::{grid-item-card} S30–S31 — Abundance Across 5 Metrics
:link: supp_s30_s31
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s31_abundance_5metrics_tertiles.png
:alt: S30–S31 — Abundance Across 5 Metrics
```
Per-cell-type abundance correlations (S30) and Rare/Medium/Abundant FM vs. TM comparisons (S31) across MAP, VoteAcc, AvgAcc, R1-corrected nDCG, and MRR using R2 post-fix outputs.
:::
:::{grid-item-card} S32–S33 — Sequencing Protocols
:link: supp_s32_s33
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s32_protocol_effect_sizes.png
:alt: S32–S33 — Sequencing Protocols
```
FM vs. TM Cohen's d effect sizes across all 5 R1-corrected accuracy metrics (S32) and full 12 methods × 9 sequencing protocols heatmaps (S33) on PBMC-Ding.
:::
:::{grid-item-card} S39–S40 — In-House AD Full Metrics
:link: supp_s39_s40
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_s40_inhouse_st_metrics.png
:alt: S39–S40 — In-House AD Full Metrics
```
Retrieval Accuracy, Diversity, and Fairness across all 12 methods on in-house AD snRNA-seq (S39; R2 SF42) and spatial transcriptomics (S40; R2 SF44) for Cell Type and Cell Type + Condition, with R1-corrected metrics, rank-order Top-K Vote Accuracy, unified 3-slice ST pooling, and fixed CellFishing.jl.
:::
:::{grid-item-card} R2 Fig R1 — End-to-End Annotation
:link: supp_r2_end2end
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_r2_end2end_annotation.png
:alt: R2 Fig R1 — End-to-End Annotation
```
Head-to-head comparison of CellTypist, scANVI, scANVI+scArches, fine-tuned FMs, and frozen retrieval FMs across Pancreas, PBMC-2026, Cerebellum-dev, Arterial-Aorta, and the 500k 6-Organ Atlas.
:::
:::{grid-item-card} R2 Fig R5 — MERFISH 291-Gene Control
:link: supp_r2_merfish
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_r2_merfish_295_control.png
:alt: R2 Fig R5 — MERFISH 291-Gene Control
```
Controlled decomposition separating targeted 291-gene panel truncation from snRNA-to-MERFISH cross-modality shift across retrieval models.
:::
:::{grid-item-card} R2 Fig R6 — Diversity Diagnostics
:link: supp_r2_diversity
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/figr5_minor4_diversity.png
:alt: R2 Fig R6 — Diversity Diagnostics
```
Post-fix unconditional Normalized Entropy vs. relevance-aware α-NDCG@50 diagnostics across all 8 benchmark datasets (Minor Comment #4).
:::
:::{grid-item-card} R2 Figs R8–R11 — Independent AD Validation
:link: supp_r2_ad_validation
:link-type: doc
:class-body: thumb-card

```{image} ../../_static/reproduced/supp/supp_r2_figr6_human_45slices.png
:alt: R2 Figs R8–R11 — Independent AD Validation
```
Multi-model replication across 45 human cortical slices (Fig R6), 80 longitudinal mouse 5xFAD slices (Fig R7), and 10 Visium-SPG slices with physical Aβ/pTau immunofluorescence (Fig R8).
:::

::::

---

## Complete Round-2 Manuscript Concordance & Reproducibility Manifest (SF01–SF70)

> **Numbering note:** In the Round-2 revised manuscript, 12 new Round-2 validation figures were inserted in order of first citation, expanding the Supplementary Information from 58 figures (R1 `S1–S58`) to **70 figures (`SF01–SF70`)**. Script filenames retain their stable R1 IDs (`supp_s01_*` .. `supp_s40_*` and `supp_r2_*`) for backward compatibility; the table below provides the exact 1-to-1 concordance.

| Manuscript R2 | Legacy Script ID | Topic | R2 Update Status | Reproducibility Path |
| :--- | :--- | :--- | :--- | :--- |
| **SF01** | S1 | Cross-platform all 21 metrics (`PBMC-Ding`, `Pancreas`) | Unchanged (R1-corrected) | `scripts/figures/supp/supp_s01_cross_platform.py` |
| **SF02, SF03** | S2, S3 | Cross-species & Cross-tech all 21 metrics | **Updated (R2 Major #2, 16 pairs)** | `supp_s02_cross_species.py`, `supp_s03_cross_tech.py` |
| **SF04** | S4 | 5-metric Spearman correlations across 8 datasets | **Updated (R2 Major #2)** | `scripts/figures/supp/supp_s04_metric_correlations.py` |
| **SF05, SF06** | S5, S6 | Correctness vs. Batch Diversity (`PBMC`..`Limb`) | **Updated (R2 Major #2 + exact Cond. Entropy)** | `supp_s05_correctness_diversity.py`, `supp_s06_correctness_diversity.py` |
| **SF07** | R2 Fig R3/R4 | Low-scoring failure-mode UMAPs & confusion matrices | **New in Round 2** | `r2_benchmarks/figures/figr3_major2_diagnostics.py` |
| **SF08–SF10** | S7–S9 | Pairwise cross-platform matrices (`PBMC`, `Pancreas`) | Unchanged | `scripts/figures/supp/supp_s7_pairwise_platforms.py` |
| **SF11** | R2 Fig R6 | Composite diversity vs. `α-NDCG@50` diagnostics | **New in Round 2** | `r2_benchmarks/figures/figr5_minor4_diversity.py` |
| **SF12** | S10 | FAISS `nlist` / `nprobe` ablation heatmap | Unchanged | `downstream_analysis/ablation_study/ablation_study.py` |
| **SF13–SF15** | S11–S13 | Retrieval depth `K` sensitivity (`PBMC`, `Aorta`, `Cerebellum`) | **Updated (R2 Major #2 + exact `s01` parity)** | `supp_s11_pbmc_k_sensitivity.py`, `supp_s12_aorta_k_sensitivity.py`, `supp_s13_cerebellum_k_sensitivity.py` |
| **SF16** | S14 | Downstream classifier robustness (`PBMC`, `Aorta`, `Cerebellum`) | **Updated (R2 Major #2 + unified mouse→human)** | `scripts/figures/supp/supp_s14_classifiers.py` |
| **SF17** | R2 Fig R1 | End-to-end cell-type annotation across 5 regimes | **New in Round 2** | `scripts/figures/supp/supp_r2_end2end_annotation.py` |
| **SF18** | S15 | Limited query pool size ($N=5\text{–}200$) & cell-type diversity (`PBMC`, `Pancreas`) | Unchanged (end-to-end reproduced) | `supp_s15af_query_size.py`, `supp_s15gl_celltype_div.py` |
| **SF19** | S16 | Adaptive local-window ($w=10$) rare-cell markers in `Pancreas` (12 models) | Unchanged (end-to-end reproduced) | `supp_s16a_ref_composition.py`, `supp_s16bcd_adaptive_examples.py`, `supp_s16efg_rare_summary.py` |
| **SF20** | S17 | Fixed $K$ vs. Adaptive-1000 on 6 common `Pancreas` cell types & accuracy coupling | Unchanged (end-to-end reproduced) | `supp_s17af_common_curves.py`, `supp_s17gl_accuracy_scatter.py` |
| **SF21, SF22** | S18, S19 | `PBMC-Ding` Top-$K$ ($100\text{–}300$) Recall, Precision, F1 & Spearman agreement | Unchanged (end-to-end reproduced) | `supp_s18a_topk_curves.py`, `supp_s18b_topk_violins.py`, `supp_s19_precision_f1_violins.py`, `supp_s19_spearman_heatmaps.py` |
| **SF23, SF24** | S20, S21 | Multi-dataset marker recovery (`Pancreas`, `RCA`, `Aorta`, `Limb`) | **Updated (R2 Major #2)** | `supp_s20_marker_recovery_bars.py`, `supp_s21_accuracy_marker_scatter.py` |
| **SF25** | S22 | Additional per-cell-type marker gene overlap tables | Unchanged | `scripts/aggregation/aggregate_fig3_deg.py` |
| **SF26, SF30–SF32** | S23, S27–S29 | Novel cell state `K` tuning, fixed 5%–30% cutoffs, adaptive thresholds | End-to-end reproduced | `supp_s23_novel_topk_auroc.py`, `supp_s27_novel_fixed_ratios.py`, `supp_s28_adaptive_examples.py`, `supp_s29_adaptive_delta.py` |
| **SF27–SF29** | S24–S26 | Ionocyte score distributions & UMAP diagnostics | Unchanged (human scRNA only) | `downstream_analysis/novel_celltype_detection/` |
| **SF33, SF34** | S30, S31 | 5-metric cell-type abundance rank correlation & FM vs. TM tertiles | **Updated (R2 Major #2 + R1 nDCG)** | `supp_s30_abundance_corr.py`, `supp_s31_abundance_tertiles.py` |
| **SF35, SF36** | S32, S33 | PBMC-Ding 9-protocol effect sizes & 5-metric heatmap | **Synced (R1-corrected nDCG)** | `supp_s32_protocol_effect_sizes.py`, `supp_s33_protocol_5metrics.py` |
| **SF37–SF41** | S34–S38 | SciPlex/PBMC drug perturbation UMAPs & FM embedding dimensions | Unchanged | Requires Zenodo `sciplex3` `.h5ad` & embeddings (`scripts/figures/fig5/fig5d_sciplex_umap.py`) |
| **SF42, SF44** | S39, S40 | In-house AD snRNA-seq & ST full 21 metrics | **Updated (`CellFishing.jl` fix + unified rank-order vote & ST pooling)** | `supp_s39_inhouse_sc_metrics.py`, `supp_s40_inhouse_st_metrics.py` |
| **SF43, SF45** | S41, S42 | In-house AD snRNA-seq & MERFISH UMAP annotations | **SF43 label fix (`SCimilarity`)** | `in_house_data/Panel_umap/` |
| **SF46** | R2 Fig R5 | MERFISH 291-gene three-factor decomposition | **New in Round 2** | `scripts/figures/supp/supp_r2_merfish_control.py` |
| **SF47–SF52** | S43–S48 | 100M Atlas retrieved cell-type / tissue distributions & Cell Ontology | **SF47–50 axis & snRNA-seq fixes** | `in_house_data/Panel_umap/` + Zenodo AD Atlas archive |
| **SF53** | S49 | Traditional-method scalability (`10^4`–`10^7` cells) | Unchanged | `scripts/figures/fig6/fig6e_embedding_time.py` / `fig6f_faiss_100m_time.py` |
| **SF54–SF60, SF69** | S50–S57 | ADHC1 & GSE220442 spatial low-similarity, Volcano, pathways, 100M atlas map | Unchanged | `in_house_data/Panel_sim/`, `scripts/figures/fig6/fig6{g,h,i,j}_*.py`, and `r2_benchmarks/` |
| **SF61–SF68** | R2 Figs R8–R11 + Galleries S1–S4 | Independent AD Visium validation (135 sections, 4 FMs, Visium-SPG IHC, full galleries) | **New in Round 2** | `supp_r2_figr6_human_45slices.py`, `supp_r2_figr7_mouse_5xfad.py`, `supp_r2_figr8_visium_spg_ihc.py`, `r2_benchmarks/plot_figr7_ad_multimodel_nature.py`, `r2_benchmarks/plot_supp_ad_125_galleries.py` |
| **SF70** | S58 | Conceptual retrieval-interface diagram | Unchanged | Conceptual schematic (Discussion) |

```{toctree}
:maxdepth: 1
:hidden:

supp_s01_s03
supp_s04
supp_s05_s06
supp_s11_s13
supp_s14
supp_s15
supp_s16
supp_s17
supp_s18_s19
supp_s20_s21
supp_s23
supp_s27
supp_s28_s29
supp_r19_novel_ext
supp_s30_s31
supp_s32_s33
supp_s39_s40
supp_r2_end2end
supp_r2_merfish
supp_r2_diversity
supp_r2_ad_validation
```
