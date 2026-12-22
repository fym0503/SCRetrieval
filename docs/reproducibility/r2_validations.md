# Revision Validation Suite (`r2_benchmarks/`)

All scripts under `r2_benchmarks/` use clean, portable environment variables (`SCRET_DATA_DIR`, `SCRET_RESULTS_DIR`, `SCRET_MODELS_DIR`, etc.) with repository-relative defaults and zero hardcoded machine paths. See [`r2_benchmarks/README.md`](https://github.com/fym0503/SCRetrieval/blob/main/r2_benchmarks/README.md) for the complete environment-variable reference.

---

## 1. 5-Regime End-to-End Annotation & 500k Multi-Organ Atlas

To evaluate frozen FM retrieval against established supervised annotation workflows (`CellTypist`, `scANVI`, `scANVI + scArches`) and task-specific fine-tuned FMs (`Geneformer-12L-30M FT`, `scGPT-human FT`), we benchmarked **11 workflows across 5 strictly zero-leakage regimes**:

1. **Pancreas (4 LOPO cross-platform splits)**
2. **PBMC-2026 (Zero-leakage Nov 2026 cohort queried against PBMC-Ding)**
3. **Cerebellum-dev (Cross-species mouse → full 179,173-cell human reference)**
4. **Arterial-Aorta (Cross-technology Slide-seq → 57,999-cell scRNA reference)**
5. **500k Multi-Organ Atlas (500,000 stratified Tabula Sapiens cells covering 180 Cell Ontology classes → 6 unseen peer-reviewed 2026 human cohorts: Lung, Small Intestine, Adipose, Kidney, Liver, Blood-Multiome)**

### Selected 5-Regime Summary (`end2end_master_v3_5regimes.csv`)

| Workflow | Category | Mean-5 Acc | Mean-5 Macro-F1 | 500k Atlas CL-Lineage F1 | 500k Setup Time | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| **scANVI + scArches** | Established classifier | **0.796** | **0.602** | 0.545 | 623 s | 2.2 GB |
| **scGPT-human (FT)** | Fine-tuned FM | 0.739 | 0.596 | **0.562** | 7,396 s (~2.1 h) | 16.1 GB |
| **scANVI (zero-shot)** | Established classifier | 0.761 | 0.595 | 0.524 | 623 s | 2.2 GB |
| **SCimilarity (frozen)** | Frozen FM retrieval | 0.728 | 0.537 | 0.532 | **210 s** (35× faster than FT) | 2.5 GB |
| **scGPT-human (frozen)** | Frozen FM retrieval | 0.708 | 0.494 | 0.515 | 531 s | 3.6 GB |
| **CellTypist (default)** | Established classifier | 0.653 | 0.510 | 0.427 | 1,643 s | 0 GB (CPU) |
| **Geneformer-12L-30M (FT)** | Fine-tuned FM | 0.684 | 0.448 | 0.515 | 7,778 s (~2.2 h) | 16.9 GB |
| **scVI (FAISS)** | Traditional retrieval | 0.624 | 0.419 | 0.518 | 320 s | 2.2 GB |
| **PCA (FAISS)** | Traditional retrieval | 0.619 | 0.366 | 0.464 | **36 s** | 0 GB (CPU) |

**Workflow execution:**
```bash
# Build 500k Tabula Sapiens reference + 6 unseen 2026 query cohorts
python r2_benchmarks/large_atlas_and_gfv1/build_large_multiorgan_atlas.py

# Run all 11 workflows modularly across CPU and GPUs
python r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py --mode cpu
python r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py --mode gpu1_fast
python r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py --mode gpu1_scgpt_ft
python r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py --mode gpu0_gf
python r2_benchmarks/large_atlas_and_gfv1/run_large_atlas_all11.py --mode merge

# Build master 5-regime summary and render Response Figure R1
python r2_benchmarks/large_atlas_and_gfv1/build_end2end_v3_and_plot_figr1.py
```

---

## 2. Major #2 Traditional-Method Audit & Post-Fix Re-evaluation

Evaluates the patched traditional-method runs (`CellFishing.jl`, `scVI`, `LDVAE`, `CellBlast`; 16 affected dataset × method pairs in total) using exact `quantitative_metrics/metrics.py` (five-metric accuracy, reference-pool nDCG@50, standalone $\alpha$-NDCG@50, and 14-Gini Retrieval Fairness):

```bash
SCRET_DATA_DIR=./data \
SCRET_FIXED_TM_DIR=./results/fixed_tm \
SCRET_RESULTS_DIR=./results \
python r2_benchmarks/run_cpu_fixes_major2_ad.py
```

See [Benchmarked Methods & Preprocessing Audit](../benchmark/methods.md) for the full 12-method before/after ranking table.

---

## 3. MERFISH 291-Gene Three-Factor Decomposition Control

Decomposes cross-technology MERFISH retrieval performance (`ADHC1_MERFISH`, 35,692 cells × 295 genes) into three orthogonal factors — **(1) reference scale**, **(2) 291-gene panel truncation**, and **(3) MERFISH vs. snRNA-seq assay shift** — under both full-gene reference embeddings (asymmetric panel) and symmetric 291-gene reference embeddings:

- **Asymmetric full-gene reference (`Stratified_100k_Atlas`, zero-padded vs. token-omitted FMs)**:
  - `SCimilarity`: `0.979` (Full scRNA) → `0.732` (291g scRNA) → `0.523` (ADHC1 MERFISH)
  - `scGPT-human`: `0.973` (Full scRNA) → `0.873` (291g scRNA) → `0.748` (ADHC1 MERFISH)
  - `Geneformer-12L-30M`: `0.969` (Full scRNA) → `0.387` (291g scRNA) → `0.281` (ADHC1 MERFISH)
- **Symmetric 291-gene reference (`Stratified_100k_Sym291`, re-embedding the reference on the shared 291-gene panel)**:
  - `SCimilarity` recovers to `0.949` (291g scRNA) and `0.771` (ADHC1 MERFISH, `+0.248` composite accuracy gain), closely matching refitted `PCA` (`0.792`), `LDVAE` (`0.781`), `scVI` (`0.778`), and symmetric `scGPT-human` (`0.787`).

```bash
python r2_benchmarks/run_gpu0_merfish_and_scanvi.py
python r2_benchmarks/large_atlas_and_gfv1/run_merfish_gf_v1.py
```

---

## 4. 135-Section Public AD Spatial Validation & Physical A$\beta$/pTau IF

We independently validated Focused AD Atlas retrieval (`1,035,180` cells; `429,588` healthy `NO` reference cells) across **135 public Visium sections** from 4 cohorts spanning human MTG, human PFC, human ITC, and longitudinal mouse 5xFAD, evaluated across **4 distinct FM architectures** (`SCimilarity`, `CellPLM`, `Geneformer-12L-30M`, `scGPT`):

| Cohort | Sections / Spots | Key Validation Signals |
|---|---|---|
| **GSE220442 Human MTG** | 6 sections (3 Ctrl vs. 3 AD; 25,293 spots) | 6/6 GM > WM (`SCimilarity`, `CellPLM`, `Geneformer`); negative within-layer PIG/DAM coupling in AD |
| **GSE233208 Human PFC** | 39 sections / 39 unique donors (10 Ctrl, 9 earlyAD, 10 sporadic AD, 10 AD-DS; 115,451 spots) | 39/39 GM > WM; negative AD-DS PIG partial correlation even after adjusting for **7 cell-type deconvolution fractions + sequencing depth + slice×layer** (`SCimilarity ρ = -0.1239, P = 1.1×10⁻⁵⁷`; `CellPLM ρ = -0.0955`; `Geneformer ρ = -0.0826`) |
| **GSE233208 Mouse 5xFAD** | 80 coronal sections (4/6/8/12 mo WT vs. 5xFAD; 212,249 spots) | Progressive 4→12 mo slice-clustered OLS GM shift (`SCimilarity t = -2.99, P = 0.0028`; `CellPLM t = -2.40`; `Geneformer t = -2.25`) and significantly stronger 12-mo 5xFAD vs. WT per-slice PIG coupling (`MWU P = 6.4×10⁻⁵` for `SCimilarity`, `1.6×10⁻⁵` for `CellPLM`) |
| **Visium-SPG AD (LIBD ITC)** | 10 human ITC sections (3 Ctrl, 7 AD) with co-registered **anti-A$\beta$ & anti-pTau IF + DAPI + cell2location** | Significant negative within-domain correlation with physical anti-A$\beta$ fluorescence (`SCimilarity ρ = -0.0293, P = 1.1×10⁻⁵`, 6/7 AD slices negative, Wilcoxon $P=0.016$; `CellPLM ρ = -0.0347, P = 2.1×10⁻⁷`, 6/7 negative, $P=0.023$; `Geneformer ρ = -0.0260, P = 1.0×10⁻⁴`) |

Notably, the 4-architecture comparison also reveals an important **spot-depth confounding diagnostic**: `scGPT` exhibits strong negative coupling to detected gene count (`MTG ρ(sim, nGenes) = -0.927`), failing GM > WM polarity (`1/45` human sections, `0/10` Visium-SPG AD sections) and showing null pathology coupling (`P = 0.69`), underscoring why multi-architecture validation and depth/composition controls are essential in spatial retrieval.

```bash
# 1. Run SCimilarity across all 125 MTG + PFC + 5xFAD sections
python r2_benchmarks/run_ad_public_validation.py

# 2. Extract CellPLM, Geneformer-12L-30M, and scGPT embeddings + GPU 1M retrieval
python r2_benchmarks/extract_cellplm_and_gf_embs.py both
python r2_benchmarks/extract_scgpt_embs.py
python r2_benchmarks/run_1m_gpu_retrieval.py --model cellplm --qry_npz ... --out_npz ...

# 3. Unified 4-architecture evaluation across 125 sections & 10 Visium-SPG AD sections
python r2_benchmarks/eval_multimodel_125slices.py
python r2_benchmarks/eval_visium_spg_ad_all4.py

# 4. Generate Response Figures R7-R10 and Supplementary Galleries S1-S4
python r2_benchmarks/figures/plot_figr7_r8_ad_125slices.py
python r2_benchmarks/figures/plot_figr9_s4_ad_visium_spg.py
python r2_benchmarks/plot_figr7_ad_multimodel_nature.py
python r2_benchmarks/plot_supp_ad_125_galleries.py
```
