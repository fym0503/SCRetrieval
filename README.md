![figure](logo/scretrieval.png)

# SCRetrieval: Benchmarking Traditional Methods and Foundation Models for Single-cell Transcriptomics Data Search and Retrieval

[![Documentation Status](https://readthedocs.org/projects/scretrieval/badge/?version=latest)](https://scretrieval.readthedocs.io/en/latest/)
[![License](https://img.shields.io/badge/license-Apache%202.0-green.svg)](LICENSE)

Complete documentation — including installation guides, dataset specifications, mathematical definitions of all 21 official metrics, and runnable end-to-end figure reproduction scripts — is hosted live on **[Read the Docs](https://scretrieval.readthedocs.io/en/latest/)** (source in [`docs/`](docs/index.md)).

---

## 📁 Directory Structure

```text
.
├── data                    # Benchmark datasets, splits, and precomputed embeddings
├── docs                    # Sphinx + MyST Read the Docs documentation site
├── downstream_analysis     # Biomarker discovery, novel cell-state detection, ablation
├── environments            # Lightweight evaluation env + 7 per-model Python/Julia envs
├── in_house_data           # AD spatial transcriptomics similarity & UMAP plotting
├── logo                    # Repository banner
├── model_inference         # Inference scripts for all 12 benchmarked methods
├── quantitative_metrics    # Official 21-metric evaluation engine (metrics.py & drivers)
├── r2_benchmarks           # Revision validation & Response Figure R1-R11 / S1-S4 scripts
├── results/source_data     # Bundled intermediate CSV source data (Main Figs. 2-6 & R2/R5)
├── retrieval               # Deterministic FAISS IVF-Flat cosine retrieval pipeline
├── scripts                 # Dataset retrieval drivers, reproduce_benchmark.py & pure-Python figures/
├── tests                   # Automated metric & pipeline integrity unit test suite
├── .readthedocs.yaml       # Read the Docs build configuration
├── LICENSE
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/fym0503/SCRetrieval.git
cd SCRetrieval
```

### 2. Lightweight Evaluation Environment (Fast Start)

To run retrieval (`retrieval/`), compute all 21 official metrics (`quantitative_metrics/`), run one-command reproduction (`scripts/reproduce_benchmark.py`), export `CellFishing.jl` outputs, or run the self-test suite (`tests/`) using precomputed embeddings, install the single Python 3.11 evaluation environment:

```bash
bash environments/env_eval_installation.sh
conda activate scretrieval-eval
```

### 3. Per-Method Inference Environments

Each benchmarked algorithm has a dedicated Python or Julia environment in **`environments/`**:

| Installation Script | Python / Julia Version | Methods Supported |
|---|---|---|
| `env_eval_installation.sh` | Python 3.11 | Retrieval (`faiss-cpu`), Metrics, `reproduce_benchmark.py`, `tests/` |
| `env1_installation.sh` | Python 3.8 | UCE, SCimilarity |
| `env2_installation.sh` | Python 3.11 | Geneformer, scFoundation, scVI, PCA, LDVAE, FAISS evaluation |
| `env3_installation.sh` | Python 3.10 | scGPT |
| `env4_installation.sh` | Python 3.10 | scMuLan |
| `env5_installation.sh` | Python 3.9 | CellPLM |
| `env6_installation.sh` | Python 3.9.19 | CellBlast |
| `env7_installation.sh` | Julia 1.6.7 | CellFishing.jl (`HDF5` + `CellFishing`) |

```bash
bash environments/env2_installation.sh
```

---

## 🚀 Quick Start

### One-Command End-to-End Reproduction

After downloading datasets and precomputed embeddings into `data/` (see [`data/README.md`](data/README.md)), reproduce retrieval and all 21 official metrics (5 accuracy metrics, normalized entropy, $\alpha$-NDCG@50, 14-Gini retrieval fairness, and exact eligible-pool random baselines) in a single deterministic pass:

```bash
python scripts/reproduce_benchmark.py \
  --data_dir ./data \
  --output_csv ./results_reproduced.csv

# Run a targeted subset (e.g., Pancreas and Arterial-RCA)
python scripts/reproduce_benchmark.py \
  --data_dir ./data \
  --datasets Pancreas Arterial-RCA \
  --output_csv ./check.csv

# Reproduce all 23 bundled Main Figure 2-6 subpanels + 38 Supplementary Figure panels (~50s)
bash scripts/reproduce/reproduce_all.sh --mode fast
```

### Step-by-Step 3-Stage Pipeline

#### Step 1: Model Inference
Generate cell embeddings from raw `.h5ad` inputs using pre-trained foundation models or traditional methods:

```bash
# Example: Geneformer (pass input .h5ad, output .npy, and optional query_index .npy)
cd model_inference/geneformer
bash run_model.sh ../../data/Pancreas/pancreas.h5ad ../../data/Pancreas/embeddings/embeds_geneformer.npy
```

For **CellFishing.jl** (Julia 1.6.7), pass reference `.h5ad`, query `.h5ad`, and output directory as positional arguments, then export standard SCRetrieval ranked CSVs + `reference_obs.csv`:

```bash
cd model_inference/cellfishing
julia run_cellfishing.jl \
  ../../data/Limb-Embryo/sc_hindlimb.h5ad \
  ../../data/Limb-Embryo/st_hindlimb.h5ad \
  ../../data/Limb-Embryo/cellfishing

python export_retrieval_csv.py \
  --neighbors_tsv ../../data/Limb-Embryo/cellfishing/neighbors_index_100.tsv \
  --ref_adata ../../data/Limb-Embryo/sc_hindlimb.h5ad \
  --qry_adata ../../data/Limb-Embryo/st_hindlimb.h5ad \
  --obs cell_type,donor_id \
  --output_dir ../../data/Limb-Embryo/cellfishing
```

#### Step 2: Cell Retrieval
```bash
cd scripts
bash PBMC-Ding_retrieval.sh
```

#### Step 3: Performance Evaluation
```bash
bash scripts/run_metric.sh
```

### Self-Test Verification

Verify metric mathematics, shell script syntax, AST integrity, and path hygiene with the bundled test suite:

```bash
python -m unittest discover -s tests -v
```

---

## 🧬 Datasets

| Setting | Dataset(s) |
|---|---|
| Multi-Platform | `PBMC-Ding` (31,021 cells, 9 platforms), `Pancreas` (6,321 cells, 4 platforms) |
| Multi-Species | `Tabula` (107,071 cells, 10 organs), `Cerebellum-dev` (294,363 cells), `Muscle-Aging` (234,230 cells) |
| Multi-Technologies | `Arterial-Aorta` (64,141 cells), `Arterial-RCA` (26,461 cells), `Limb-Embryo` (92,664 cells/spots: 77,678 scRNA + 14,986 Visium) |
| Novel Cell Discovery | `Ionocyte` (92,939 cells), `COVID` (38,686 cells) |
| Disease Application | `AD-Atlas` (1,035,180-cell Focused AD Atlas / 1,329,019-cell full brain atlas) |

For cross-species datasets, mouse-to-human orthologous gene mappings extracted from the [Mouse Genome Informatics (MGI) database](https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt) (`HOM_MouseHumanSequence.rpt`) are provided. All datasets and precomputed embeddings are documented in [`data/README.md`](data/README.md).

---

## 🧠 Benchmarked Algorithms

### Traditional Methods (TMs)
- [CellFishing.jl](https://genomebiology.biomedcentral.com/articles/10.1186/s13059-019-1639-x)
- PCA
- [scVI](https://www.nature.com/articles/s41592-018-0229-2)
- [CellBlast](https://www.nature.com/articles/s41467-020-17281-7)
- [LDVAE](https://www.nature.com/articles/s41592-018-0229-2)

### Foundation Models (FMs)
- [Geneformer](https://www.nature.com/articles/s41586-023-06139-9)
- [scFoundation](https://www.nature.com/articles/s41592-024-02305-7)
- [scGPT](https://www.nature.com/articles/s41592-024-02201-0)
- [UCE](https://www.biorxiv.org/content/10.1101/2023.11.28.568918v1)
- [SCimilarity](https://www.nature.com/articles/s41586-024-08411-y)
- [scMuLan](https://www.biorxiv.org/content/10.1101/2024.01.25.577152v1)
- [CellPLM](https://www.biorxiv.org/content/10.1101/2023.10.03.560734v1)

---

## 📊 Downstream Evaluation & Revision Validations

- **Biomarker / DEG Discovery**: [`downstream_analysis/deg_detection/README.md`](downstream_analysis/deg_detection/README.md)
- **Novel Cell State Identification**: [`downstream_analysis/novel_celltype_detection/README.md`](downstream_analysis/novel_celltype_detection/README.md) — supports configurable `--window_fraction` / `--window_size` in [`adaptive_threshold.py`](downstream_analysis/novel_celltype_detection/adaptive_threshold.py) for rare populations down to 0.1%.
- **Traditional-Method Preprocessing Fixes**: [`model_inference/cellfishing/run_cellfishing.jl`](model_inference/cellfishing/run_cellfishing.jl) (raw integer counts, case-insensitive cross-species alignment, and sorted per-column `SparseMatrixCSC` indices), [`model_inference/scvi/train_scvi_paired.py`](model_inference/scvi/train_scvi_paired.py), [`model_inference/linearscvi/train_linearscvi_paired.py`](model_inference/linearscvi/train_linearscvi_paired.py), and [`model_inference/cellblast/embeddings_paired.py`](model_inference/cellblast/embeddings_paired.py).
- **Revision Validation Suite ([`r2_benchmarks/`](r2_benchmarks/README.md))**: 5-regime end-to-end annotation benchmark including the 500k multi-organ Tabula Sapiens → 6×2026 zero-leakage atlas, MERFISH 291-gene three-factor decomposition control, and multi-architecture (`SCimilarity`, `CellPLM`, `scGPT`, `Geneformer-12L-30M`) 135-section public AD spatial validation (`GSE220442`, `GSE233208`, and `Visium-SPG AD` with co-registered anti-A$\beta$ / anti-pTau IF).

---

## 📜 License

This project is licensed under the terms of the [LICENSE](LICENSE) file included in the repository.

## 👩‍💻 Authors & Acknowledgements

For issues or questions, please open an issue on the [GitHub repository](https://github.com/fym0503/SCRetrieval).

© 2025-2026 SCRetrieval. Licensed under the Apache License 2.0.
