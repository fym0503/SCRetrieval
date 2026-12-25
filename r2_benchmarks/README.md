# Revision Validation & Benchmark Scripts (`r2_benchmarks/`)

This directory contains the reproducible validation, ablation, and plotting scripts developed for the SCRetrieval revision analyses, spanning end-to-end cell-type annotation, post-fix traditional-method re-evaluation, MERFISH 291-gene panel decomposition, multi-architecture 135-section Alzheimer's disease (AD) spatial validation, and rare novel-cell detection window sensitivity.

## Environment Variables

All scripts default to clean repository-relative directories (`<repo>/data`, `<repo>/results`, `<repo>/models`) and accept overrides via environment variables:

| Environment Variable | Default | Purpose |
|---|---|---|
| `SCRET_DATA_DIR` | `<repo>/data` | Root directory for benchmark `.h5ad` datasets and precomputed embeddings |
| `SCRET_RESULTS_DIR` | `<repo>/results` | Root output directory for CSV/JSON summaries and intermediate arrays |
| `SCRET_MODELS_DIR` | `<repo>/models` | Root directory for pretrained foundation model checkpoints |
| `SCRET_END2END_DIR` | `$SCRET_RESULTS_DIR/end2end` | End-to-end annotation benchmark inputs/outputs |
| `SCRET_LARGE_ATLAS_DIR` | `$SCRET_END2END_DIR/large_atlas` | 500k Tabula Sapiens → 6×2026 multi-organ benchmark directory |
| `SCRET_FIXED_TM_DIR` | `$SCRET_RESULTS_DIR/fixed_tm` | Regenerated post-fix traditional-method embeddings / CellFishing TSVs |
| `SCRET_MERFISH_DIR` | `$SCRET_DATA_DIR/merfish_control` | MERFISH 291-gene three-factor decomposition datasets & outputs |
| `SCRET_AD_DATA_DIR` | `$SCRET_DATA_DIR/ad_validation` | Public AD spatial cohorts (`GSE220442`, `GSE233208`) and Focused AD Atlas reference metadata/embeddings |
| `SCRET_AD_RESULTS_DIR` | `$SCRET_RESULTS_DIR/ad_validation` | AD spatial validation summaries, per-slice correlations, and multi-model scores |
| `SCRET_SPG_DIR` | `$SCRET_RESULTS_DIR/visium_spg_ad` | Visium-SPG AD (`10` human ITC sections with on-slide anti-Aβ / anti-pTau IF) inputs & outputs |
| `SCRET_FIGURES_DIR` | `$SCRET_RESULTS_DIR/figures` | Output directory for publication-grade PDF/PNG figures |
| `SCIMILARITY_MODEL_DIR` | `$SCRET_MODELS_DIR/scimilarity/annotation_model_v1` | SCimilarity checkpoint directory |
| `GENEFORMER_V1_DIR` | `$SCRET_MODELS_DIR/gf_v1_12L_30M` | Manuscript Geneformer V1 (`gf-12L-30M-i2048`) + 30M gene dictionaries |
| `SCGPT_REPO_DIR` / `SCGPT_CKPT_DIR` | `$SCRET_MODELS_DIR/scGPT`, `$SCRET_MODELS_DIR/scGPT-human` | Official scGPT source repo and `scGPT-human` checkpoint |
| `CELLPLM_REPO_DIR` / `CELLPLM_CKPT_DIR` | `$SCRET_MODELS_DIR/CellPLM`, `$CELLPLM_REPO_DIR/ckpt` | CellPLM source repo and `20231027_85M` checkpoint |

## Script Inventory & Reproducibility Map

| Script | Analysis Scope | Reproduces |
|---|---|---|
| `run_celltypist_3datasets.py` | CellTypist (default & majority voting) on Pancreas (4 LOPO splits), PBMC-2026 (zero-leakage), and Cerebellum-dev (h→m) | Response Table R1, Fig. R1a–b |
| `run_scimilarity_all4.py` | Frozen SCimilarity (`annotation_model_v1`) + FAISS Top-50 with timing & VRAM across 4 core regimes | Response Table R1, Fig. R1a–b |
| `run_gpu0_merfish_and_scanvi.py` | Stage 1: MERFISH 291-gene three-factor decomposition (`SCimilarity`, `scGPT`, `Geneformer`, `PCA`, `scVI`, `LDVAE`); Stage 2: Canonical `scANVI` + `scArches` across 4 core regimes | Response Tables R1, R6–R7; Figs. R1, R3 |
| `run_merfish_sym291_scim_scgpt.py` | Symmetric 291-gene reference control (`Stratified_100k_Sym291`) for `SCimilarity` and `scGPT-human` on ADHC1 MERFISH & snRNA-seq | Response Table R7, Fig. R3 |
| `run_merfish_sym291_gf_tokenize.py` / `run_merfish_sym291_gf_eval.py` | Symmetric 291-gene reference tokenization & `Geneformer-12L-30M` evaluation on ADHC1 MERFISH & snRNA-seq | Response Table R7, Fig. R3 |
| `run_geneformer_ft.py` | Zero-leakage frozen & fine-tuned `Geneformer` end-to-end cell-type annotation helper module | Response Table R1, Fig. R1 |
| `run_scgpt_end2end.py` / `run_scgpt_official_collator_all4.py` | Zero-leakage `scGPT-human` model loader, official `DataCollator` binning, and 4-dataset frozen/fine-tuned runner | Response Table R1, Fig. R1 |
| `run_gpu1_gf_and_scgpt_fixes.py` | Fixed Geneformer-V2 frozen CLS + unified official `DataCollator` `scGPT-human` (frozen & fine-tuned) across core regimes | Response Table R1, Fig. R1 |
| `large_atlas_and_gfv1/build_large_multiorgan_atlas.py` (+ `cz_manifest.json`) | Builds the stratified 500,000-cell Tabula Sapiens reference (180 CL classes) and 6 independent 2026 unseen organ cohorts from CellxGene (`cz_manifest.json`) | Response Table R1, Fig. R1c–d |
| `large_atlas_and_gfv1/run_large_atlas_all11.py` | Modular CLI (`--mode cpu \| gpu1_fast \| gpu1_scgpt_ft \| gpu0_gf \| merge`) evaluating all 11 annotation workflows on the 500k multi-organ atlas | Response Table R1, Fig. R1c–d |
| `large_atlas_and_gfv1/run_gf_v1_all4_and_ablation.py` | Exact manuscript `Geneformer-12L-30M` (V1) frozen & fine-tuned across 4 core regimes + Arterial-Aorta LR/epoch/linear-probe source-overfitting ablation | Response Table R1, Fig. R1a–b, e |
| `large_atlas_and_gfv1/run_merfish_gf_v1.py` | Exact manuscript `Geneformer-12L-30M` (V1) MERFISH 291-gene panel decomposition | Response Table R7, Fig. R3 |
| `large_atlas_and_gfv1/build_end2end_v3_and_plot_figr1.py` | Builds master 5-regime CSV (`end2end_master_v3_5regimes.csv`) and renders 5-panel Response Figure R1 | Response Table R1, Fig. R1 |
| `run_cpu_fixes_major2_ad.py` | Part 1: Evaluates patched traditional-method runs with exact `metrics.py` (five-metric accuracy, $\alpha$-NDCG@50, 14-Gini Fairness; all 16 bug-fixed pairs evaluated uniformly via `scripts/reproduce_benchmark.py`); Part 2: Slice-clustered OLS & per-slice within-layer Spearman $\rho$ across 125 AD sections | Response Tables R3–R5, R8; Figs. R2, R5–R6 |
| `run_ad_public_validation.py` | Evaluates SCimilarity across all 125 Visium sections (`GSE220442` MTG 6 slices, `GSE233208` PFC 39 slices + Braak/Plaque, `GSE233208` 5xFAD 80 slices) against the 1,035,180-cell Focused AD Atlas | Response Table R9, Figs. R5–R6 |
| `extract_scgpt_embs.py` | Extracts `scGPT-human` embeddings for all 125 public AD Visium sections | Response Fig. R7 |
| `extract_cellplm_and_gf_embs.py` | Extracts `CellPLM` (`20231027_85M`) and `Geneformer-12L-30M` embeddings for all 125 public AD Visium sections | Response Fig. R7 |
| `run_1m_gpu_retrieval.py` | GPU exact cosine Top-50 retrieval against the 1,035,180-cell Focused AD Atlas (429,588 healthy `NO` cells) | Response Fig. R7 |
| `eval_multimodel_125slices.py` | Unified 4-architecture (`SCimilarity`, `CellPLM`, `Geneformer`, `scGPT`) statistical evaluation across all 125 AD Visium sections | Response Fig. R7 |
| `eval_visium_spg_ad_all4.py` | Evaluates all 4 foundation models on 10 human ITC Visium-SPG AD sections against co-registered physical anti-A$\beta$ / anti-pTau IF + DAPI + cell2location | Response Fig. R8, Fig. S4 |
| `plot_figr7_ad_multimodel_nature.py` | Renders Nature-grade 5-panel Response Figure R7 (cross-architecture AD robustness across 125 sections) | Response Fig. R7 |
| `plot_supp_ad_125_galleries.py` | Renders full-coverage Supplementary Galleries S1–S3 visualizing all 39 human PFC and 80 mouse 5xFAD sections | Supplementary Figs. S1–S3 |
| `run_window_sensitivity.py` | Controlled simulation demonstrating adaptive novel-cell window sizing (`--window_fraction` / `--window_size`) down to 0.1% rare populations | Adaptive threshold validation |
