# Quickstart

This walkthrough covers (1) one-command benchmark reproduction, (2) the full 3-step Inference → Retrieval → Evaluation pipeline, (3) `CellFishing.jl` execution and CSV export, and (4) self-test verification.

---

## 1. Self-Test Verification (Run First)

After activating `scretrieval-eval` (or any Python 3.11 environment with `numpy`, `pandas`, and `anndata`), run the bundled unit test suite to verify metric mathematics, script syntax, AST validity, and path hygiene:

```bash
python -m unittest discover -s tests -v
```

All **42 unit tests** (`test_retrieval_metrics.py`, `test_adaptive_threshold.py`, and `test_pipeline_integrity.py`) should pass in ~1–2 seconds without requiring any external data download.

To verify figure reproduction immediately from the bundled source CSVs (~25 seconds, zero external downloads):

```bash
bash scripts/reproduce/reproduce_all.sh --mode fast
```

---

## 2. One-Command End-to-End Reproduction

Once datasets and precomputed embeddings are downloaded into `data/` (see [Datasets & Precomputed Embeddings](../benchmark/datasets.md)), reproduce retrieval and all **21 official metrics** through a single unified code path (`retrieval/faiss_retrieval.py` + `quantitative_metrics/metrics.py`):

```bash
# Reproduce all available datasets and methods
python scripts/reproduce_benchmark.py \
  --data_dir ./data \
  --output_csv ./results_reproduced.csv

# Reproduce a specific subset of datasets and methods
python scripts/reproduce_benchmark.py \
  --data_dir ./data \
  --datasets Pancreas Arterial-RCA \
  --methods scfoundation scimilarity scgpt pca \
  --output_csv ./subset_check.csv
```

Optionally verify exact numerical parity against a reference table:

```bash
python scripts/reproduce_benchmark.py \
  --data_dir ./data \
  --datasets Pancreas Arterial-RCA \
  --output_csv ./check.csv \
  --verify_against path/to/reference_table.csv
```

---

## 3. Step-by-Step 3-Stage Pipeline

### Step 1: Model Inference

Generate `.npy` cell embeddings from `.h5ad` files using the model-specific environment (`env1`–`env6`):

```bash
# Example: Geneformer (env2)
cd model_inference/geneformer
bash run_model.sh ../../data/Pancreas/pancreas.h5ad ../../data/Pancreas/embeddings/embeds_geneformer.npy

# Example: Patched paired scVI on raw integer counts (env2)
cd model_inference/scvi
python train_scvi_paired.py \
  --input_adata ../../data/Arterial-Aortia/aorta_sc.h5ad \
  --pair_adata ../../data/Arterial-Aortia/aorta_st.h5ad \
  --output_data ../../data/Arterial-Aortia/embeddings/scvi/sc_embeds.npy \
  --output_pair_data ../../data/Arterial-Aortia/embeddings/scvi/st_embeds.npy
```

#### Special Case: `CellFishing.jl` (Julia 1.6.7)

`CellFishing.jl` performs bit-vector LSH indexing and neighbor search directly in Julia (`env7`), outputting `neighbors_index_100.tsv`. Convert the TSV into standard SCRetrieval ranked CSVs (`cell_type.csv`, `batch.csv`, `reference_obs.csv`) via `export_retrieval_csv.py`:

```bash
cd model_inference/cellfishing

# 1. Run CellFishing.jl (handles raw integer counts, uppercase gene alignment, sorted CSC)
julia run_cellfishing.jl \
  ../../data/Limb-Embryo/sc_hindlimb.h5ad \
  ../../data/Limb-Embryo/st_hindlimb.h5ad \
  ../../data/Limb-Embryo/cellfishing/st_sc

# 2. Export standard SCRetrieval ranked CSVs + complete reference_obs.csv
python export_retrieval_csv.py \
  --neighbors_tsv ../../data/Limb-Embryo/cellfishing/st_sc/neighbors_index_100.tsv \
  --ref_adata ../../data/Limb-Embryo/sc_hindlimb.h5ad \
  --qry_adata ../../data/Limb-Embryo/st_hindlimb.h5ad \
  --obs cell_type,donor_id \
  --output_dir ../../data/Limb-Embryo/cellfishing/st_sc
```

### Step 2: Cell Retrieval

Run dataset-specific retrieval scripts in `scripts/` (invoking `retrieval/main.py` with FAISS IVF-Flat L2-normalized inner product, `nlist=32`, `nprobe=4`):

```bash
cd scripts
bash PBMC-Ding_retrieval.sh
```

Each run writes:
- `index.csv` — Query index and Top-$K$ reference indices (`Query`, `Result-1` … `Result-K`)
- `distances.npy` — Top-$K$ inner-product similarity scores
- `reference_obs.csv` — Complete eligible reference pool metadata (mandatory for corrected nDCG@50, Normalized Entropy@50, and $\alpha$-NDCG@50)
- `<obs_col>.csv` — Ranked cell-type and batch/assay labels (`donor_id` is saved as `batch.csv`)

### Step 3: Quantitative Metric Evaluation

Compute all 21 official retrieval metrics across all benchmark settings:

```bash
bash scripts/run_metric.sh
```

`run_metric.sh` automatically resolves its directory and executes all five drivers inside `quantitative_metrics/` (`PBMC-Ding`, `Pancreas`, `Multi-Species`, `Multi-Tech`, `Tabula`).
