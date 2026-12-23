# Extended Validations (Large-Scale Atlas & Spatial AD)

Beyond the core benchmark in Main Figures 2–6, SCRetrieval provides four self-contained validation workflows under `r2_benchmarks/`. Every script resolves input and output directories through portable environment variables (`SCRET_DATA_DIR`, `SCRET_RESULTS_DIR`, `SCRET_MODELS_DIR`, `SCRET_FIGURES_DIR`) with repository-relative defaults.

---

## 1. Diversity Decomposition ($\alpha$-NDCG@50 vs. Composite Diversity)

**Runs out-of-the-box (~2 seconds, bundled CSV):** Compares composite retrieval diversity against standalone relevance-aware $\alpha$-NDCG@50 and normalized batch entropy across all 12 methods and all 8 datasets.

```bash
python r2_benchmarks/figures/figr5_minor4_diversity.py \
  --input results/source_data/major2/fig2_benchmark_8ds_12methods.csv \
  --out results/figures/extended/diversity_vs_alpha_ndcg_8ds.pdf
```

---

## 2. 500k Multi-Organ Zero-Leakage Annotation Benchmark

Benchmarks **11 end-to-end workflows** (frozen FM retrieval, fine-tuned FMs, `CellTypist`, `scANVI`, `scANVI + scArches`, `scVI`, and `PCA`) across 5 zero-leakage regimes, scaling up to a **500,000-cell Tabula Sapiens reference** queried by **6 unseen 2026 human cohorts** (Lung, Small Intestine, Adipose, Kidney, Liver, Blood-Multiome).

```bash
# Step 1. Assemble the 500k Tabula Sapiens reference & 6 unseen 2026 query cohorts
python r2_benchmarks/large_atlas_and_gfv1/build_large_multiorgan_atlas.py

# Step 2. Execute all 11 annotation workflows (modular CPU / GPU stages)
python r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py --mode cpu
python r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py --mode gpu1_fast
python r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py --mode gpu1_scgpt_ft
python r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py --mode gpu0_gf
python r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py --mode merge

# Step 3. Aggregate the 5-regime master table and render the Pareto scaling figure
python r2_benchmarks/large_atlas_and_gfv1/build_end2end_v3_and_plot_figr1.py
```

Key summary numbers are bundled in [`results/source_data/r2_summaries/end2end_master_v3_5regimes.csv`](https://github.com/fym0503/SCRetrieval/blob/main/results/source_data/r2_summaries/end2end_master_v3_5regimes.csv) (`scANVI + scArches` mean-5 Acc `0.796`, `SCimilarity` frozen `0.728` in `210 s` setup vs. `scGPT-human` FT `0.739` in `7,396 s`).

---

## 3. MERFISH 291-Gene Panel-Mismatch Control

Isolates reference scale, 291-gene targeted panel truncation, and cross-modality assay shift on hippocampal MERFISH (`ADHC1`, 35,692 cells × 295 genes) by comparing asymmetric full-gene references against symmetric 291-gene references across 6 models (`SCimilarity`, `scGPT`, `Geneformer`, `PCA`, `scVI`, `LDVAE`).

```bash
# Step 1. Run asymmetric vs. symmetric 291-gene MERFISH controls
python r2_benchmarks/run_gpu0_merfish_and_scanvi.py
python r2_benchmarks/large_atlas_and_gfv1/run_merfish_gf_v1.py

# Step 2. Render spatial lineage maps & 3-factor accuracy decomposition
python r2_benchmarks/figures/plot_figr4_merfish_decomposition.py
```

Re-embedding the reference symmetrically on the shared 291-gene panel recovers `SCimilarity` composite accuracy on `ADHC1` MERFISH from `0.523` to `0.771` (`+0.248`), matching refitted `PCA` (`0.792`), `LDVAE` (`0.781`), `scVI` (`0.778`), and symmetric `scGPT` (`0.787`).

---

## 4. 135-Section Public AD Spatial Validation & Physical A$\beta$/pTau IF

Validates Focused AD Atlas retrieval (`1,035,180` cells; `429,588` healthy reference cells) across **135 public Visium sections** (`GSE220442` human MTG 6 slices, `GSE233208` human PFC 39 slices / 39 donors, `GSE233208` longitudinal 5xFAD mouse 80 slices, and 10 human ITC Visium-SPG sections with co-registered anti-A$\beta$ & anti-pTau immunofluorescence) across **4 foundation model architectures** (`SCimilarity`, `CellPLM`, `Geneformer-12L-30M`, `scGPT`).

```bash
# Step 1. Baseline SCimilarity retrieval across 125 public MTG + PFC + 5xFAD sections
python r2_benchmarks/run_ad_public_validation.py

# Step 2. Multi-architecture embedding extraction (CellPLM, Geneformer-12L-30M, scGPT) & 1M GPU retrieval
python r2_benchmarks/extract_cellplm_and_gf_embs.py both
python r2_benchmarks/extract_scgpt_embs.py
python r2_benchmarks/run_1m_gpu_retrieval.py --model cellplm --qry_npz path/to/qry.npz --out_npz path/to/out.npz

# Step 3. Slice-clustered OLS, within-layer PIG/DAM partial correlations, and physical IF coupling
python r2_benchmarks/eval_multimodel_125slices.py
python r2_benchmarks/eval_visium_spg_ad_all4.py

# Step 4. Render multi-cohort spatial panels, IF halo validation, and full slice galleries
python r2_benchmarks/figures/plot_figr7_r8_ad_125slices.py
python r2_benchmarks/figures/plot_figr9_s4_ad_visium_spg.py
python r2_benchmarks/plot_figr7_ad_multimodel_nature.py
python r2_benchmarks/plot_supp_ad_125_galleries.py
```

---

## 5. Embedding-Space Failure Mode Diagnostics (Pancreas & Arterial-RCA)

Computes cosine UMAP projections and confusion matrices diagnosing why frozen `Geneformer` struggles on cross-platform Pancreas endocrine subtypes and why sparse Slide-seq `Arterial-RCA` collapses toward low-UMI lymphocytes under `PCA`/`LDVAE`:

```bash
# Step 1. Compute Pancreas & reference-projected Arterial-RCA UMAP caches
python r2_benchmarks/figures/compute_major2_umaps.py

# Step 2. Render 8-panel diagnostic figure (UMAPs, confusion matrix, UMI depth, vote collapse)
python r2_benchmarks/figures/figr3_major2_diagnostics.py
```
