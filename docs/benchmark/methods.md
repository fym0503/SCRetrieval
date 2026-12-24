# Benchmarked Methods & Preprocessing Audit

SCRetrieval benchmarks **12 cell-retrieval methods**: **7 single-cell Foundation Models (FMs)** evaluated strictly in zero-shot / frozen-embedding mode and **5 Traditional Methods (TMs)** trained or indexed directly on the benchmark datasets.

---

## Overview of All 12 Methods (Response Table R6)

| Method | Family | Env | Emb. Dim | Gene ID Format | Normalization / Input Encoding | Unmeasured-Gene Handling (e.g., 291-Gene Shared MERFISH Panel) |
|---|---|---|---:|---|---|---|
| **scFoundation** | FM | `env2` | 3,072 | HGNC symbol (19,264 vocab) | Library-size + `log1p` + total-count $S/T$ tokens | Zero-filled in 19,264-gene input vector |
| **UCE** | FM | `env1` | 1,280 | HGNC symbol (ESM2 protein emb.) | Probabilistic sampling weighted by `log1p` expression | Omitted from sampled gene token sequence |
| **SCimilarity** | FM | `env1` | 128 | HGNC symbol (28,231 vocab) | Library-size $10^4$ + `log1p` (`lognorm_counts`) | Zero-filled in 28,231-gene input vector (`align_dataset`) |
| **CellPLM** | FM | `env5` | 512 | HGNC / Ensembl (`20231027_85M`) | Native `CellEmbeddingPipeline` (joint scRNA + ST pretraining) | Omitted from gene token sequence |
| **scGPT** | FM | `env3` | 512 | HGNC symbol (60,697 vocab) | Library-size $10^4$ + `log1p` + 51-bin quantile binning (`max_len=1200`, 3,000 HVGs) | Omitted from token sequence (no zero-padding) |
| **scMuLan** | FM | `env4` | 1,120 | HGNC uniform symbol (42,117 vocab) | Library-size $10^4$ + `log1p` (`GeneSymbolUniform`) | Zero-filled during symbol alignment; non-zero genes tokenized |
| **Geneformer** | FM | `env2` | 511 *(512)* | Ensembl gene ID (rank-value vocab) | Library-size $10^4$ / gene-median rank-value encoding (`max_len=2048`, `emb_layer=-1` → `hidden_states[-2]`) | Omitted from rank-ordered token sequence |
| **CellFishing.jl** | TM | `env7` | LSH bits | Shared uppercase gene symbols | Raw integer counts + bit-vector LSH (`CellFishing.CellIndex`) | Discarded; re-indexed on shared gene intersection |
| **scVI** | TM | `env2` | 10 *(30 in R2)* | Shared uppercase gene symbols | Raw integer counts (negative-binomial VAE) | Discarded; retrained on shared gene intersection |
| **LDVAE** | TM | `env2` | 10 *(30 in R2)* | Shared uppercase gene symbols | Raw integer counts (linear-decoder NB VAE) | Discarded; retrained on shared gene intersection |
| **CellBlast** | TM | `env6` | 10 | Shared uppercase gene symbols | Library-size + `log1p` / Seurat HVG selection | Discarded; retrained on shared gene intersection |
| **PCA** | TM | `env2` | 30 *(50 in R2)* | Shared uppercase gene symbols | Raw 30 PCs on `adata.X` in main benchmark (`10^4 + log1p`, 50 PCs in R2 control) | Discarded; refitted on shared gene intersection |

:::{admonition} Implementation Note on Geneformer Embedding Extraction (`h5ad_to_dataset.py`)
:class: note
1. In Geneformer's `EmbExtractor`, `emb_layer=-1` extracts the **penultimate transformer layer** (`hidden_states[-2]`), matching Manuscript / Response Table R6 and `r2_benchmarks/large_atlas_and_gfv1/run_gf_v1_all4_and_ablation.py`.
2. In `model_inference/geneformer/utils/h5ad_to_dataset.py`, `embs.iloc[:, :-3]` is preserved for exact backward parity with the precomputed 511-dim benchmark embeddings (`emb_label=["celltype", "index"]` appends 2 metadata columns).
:::

---

## Round 2 Traditional-Method Preprocessing Audit & Bug-Fix Changelog

During Round 2 (Major Comment #2), we audited every traditional-method dataset pair for preprocessing and alignment bugs. Three root-cause bugs were identified, patched in `model_inference/`, and re-evaluated across all **16 affected dataset × method pairs**:

1. **Cross-species gene-casing mismatch (`Cerebellum-dev`, `Muscle-Aging`)**:
   - Mouse `.h5ad` files used title-case symbols (`Actb`) while human files used uppercase symbols (`ACTB`), causing homologous genes to fail alignment across species.
   - **Fix**: Enforced uppercase symbol alignment (`var_names.str.upper()`) with deterministic deduplication in `run_cellfishing.jl`, `train_scvi_paired.py`, `train_linearscvi_paired.py`, `embeddings_paired.py`, and `run_pca_paired.py`.
2. **Non-integer log-normalized `.X` fed into count-based models (`Muscle-Aging`, `Limb-Embryo`, `Arterial-Aorta`, `Arterial-RCA`)**:
   - Passing log-normalized floats into `scVI` / `LDVAE` negative-binomial likelihoods or `CellFishing.jl` integer LSH violated model input assumptions across all 12 count-based runs on these four datasets.
   - **Fix**: Automatic detection of non-integer `.X` with fallback to `.raw.X` (or `round(expm1(X))` only if `.raw.X` is absent), preserving exact `var_names` alignment.
3. **Unsorted SciPy CSR indices breaking Julia `SparseMatrixCSC` row slicing (`run_cellfishing.jl`)**:
   - SciPy CSR matrices read from HDF5 can store unsorted column indices per row. Constructing `SparseMatrixCSC` directly in Julia without per-column sorting silently corrupted row-slice lookups on Slide-seq datasets (`Arterial-Aorta`, `Arterial-RCA`).
   - **Fix**: Strictly sort `rowval` (and paired `int_vals`) within each column before constructing `SparseMatrixCSC`, and relax feature selection if any cell has zero counts across selected features.

### Post-Fix Overall Benchmark Ranking (8 Core Datasets, Five-Metric Accuracy & 14-Gini Fairness)

| Post-Fix Rank | Method | Family | Pre-Fix Acc | Post-Fix Acc | Cross-Platform (2) | Cross-Species (3) | Cross-Tech (3) | Composite Div | Standalone $\alpha$-NDCG@50 | Retrieval Fairness |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **scFoundation** | FM | 0.6822 | **0.6822** | 0.8280 | 0.6819 | **0.5854** | 0.4603 | 0.4992 | 0.6908 |
| **2** | **UCE** | FM | 0.6614 | **0.6614** | 0.7711 | 0.7018 | 0.5477 | 0.4777 | 0.5032 | 0.6929 |
| **3** | **SCimilarity** | FM | 0.6569 | **0.6569** | **0.8882** | 0.6961 | 0.4634 | 0.5162 | **0.5168** | **0.7016** |
| **4** | **CellPLM** | FM | 0.6233 | **0.6233** | 0.7345 | 0.6277 | 0.5446 | 0.4614 | 0.4716 | 0.6620 |
| **5** | **CellFishing.jl** | TM | 0.3702 | **0.6214** | 0.8758 | **0.7048** | 0.3683 | 0.4665 | 0.4704 | 0.6949 |
| **6** | **scVI** | TM | 0.4632 | **0.6070** | 0.8427 | 0.6929 | 0.3640 | 0.4222 | 0.4289 | 0.6517 |
| **7** | **scGPT** | FM | 0.5989 | **0.5989** | 0.7855 | 0.6797 | 0.3936 | **0.5219** | 0.4891 | 0.6752 |
| **8** | **scMuLan** | FM | 0.5791 | **0.5791** | 0.7751 | 0.6766 | 0.3510 | 0.4990 | 0.4762 | 0.6778 |
| **9** | **LDVAE** | TM | 0.3788 | **0.5188** | 0.7869 | 0.6369 | 0.2221 | 0.4035 | 0.3777 | 0.6016 |
| **10** | **Geneformer** | FM | 0.5100 | **0.5100** | 0.6282 | 0.5910 | 0.3501 | 0.4496 | 0.4295 | 0.6393 |
| **11** | **CellBlast** | TM | 0.4141 | **0.4853** | 0.5754 | 0.6229 | 0.2877 | 0.3645 | 0.3521 | 0.5764 |
| **12** | **PCA** | TM | 0.4719 | **0.4719** | 0.7156 | 0.6528 | 0.1285 | 0.3689 | 0.3482 | 0.5385 |

**Key takeaway:** Fixing traditional-method preprocessing dramatically recovers `CellFishing.jl` (`0.370 → 0.621`, #12 → #5, #2 in fairness) and `scVI` (`0.463 → 0.607`, #9 → #6), making them competitive with frozen foundation models on cross-platform and cross-species scRNA-seq, while the **top 4 overall methods remain zero-shot foundation models** (`scFoundation`, `UCE`, `SCimilarity`, `CellPLM`), driven primarily by their 18–22 percentage-point advantage on cross-technology spatial shift (`0.545–0.585` for the top three spatial FMs vs. `0.368` for the strongest TM).
