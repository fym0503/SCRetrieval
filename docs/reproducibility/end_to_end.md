# End-to-End Reproduction Guide

SCRetrieval is organized around **runnable end-to-end scripts** so you can either verify the repository and regenerate manuscript figures in **30 seconds** from bundled source data, or rerun the **entire pipeline from raw `.h5ad` files**.

```{mermaid}
flowchart LR
    A["Raw .h5ad Datasets<br/>(data/)"] --> B["Model Inference<br/>(model_inference/)"]
    B --> C["FAISS IVF-Flat Retrieval<br/>& 21 Official Metrics<br/>(scripts/reproduce_benchmark.py)"]
    C --> C2["Upstream Aggregation<br/>(scripts/aggregation/)"]
    C2 --> D["Main & Supp Plots<br/>(scripts/figures/fig2..fig6, supp/)"]
    E["Bundled Source CSVs<br/>(results/source_data/)"] -. "Fast Track (~35s)" .-> D
```

---

## Choose Your Reproduction Mode

::::{tab-set}

:::{tab-item} Fast Track (~40s, No Large Downloads)
Verify the metric engine and pipeline integrity with the automated test suite, then regenerate all **23 bundled main-figure subpanels** and **32 end-to-end Supplementary Figures** directly from `results/source_data/`:

```bash
# 1. Install and activate the lightweight Python 3.11 evaluation environment
bash environments/env_eval_installation.sh
conda activate scretrieval-eval

# 2. Run all automated unit & integrity tests (~1.5s)
python -m unittest discover -s tests -v

# 3. Reproduce Main Figures 2–6 (23 bundled subpanels) + all 32 Supplementary Figures (~50s)
bash scripts/reproduce/reproduce_all.sh --mode fast --out-dir ./results/figures
```
:::

:::{tab-item} Full Pipeline (From Raw Datasets & Embeddings)
After downloading the benchmark datasets and precomputed embeddings into `data/` (see [Datasets & Data Organization](../benchmark/datasets.md)), run the complete end-to-end retrieval, evaluation, and plotting workflow:

```bash
# Step 1. Core retrieval benchmark (8 datasets x 12 methods -> FAISS IVF-Flat + 21 metrics -> Fig. 2)
bash scripts/reproduce/reproduce_fig2.sh \
  --mode full \
  --data-dir ./data \
  --out-dir ./results/figures

# Step 2. Downstream marker gene recovery (Fig. 3) & novel cell state detection (Fig. 4)
bash scripts/reproduce/reproduce_fig3.sh --mode full --out-dir ./results/figures
bash scripts/reproduce/reproduce_fig4.sh --mode full --out-dir ./results/figures

# Step 3. Challenges & optimization strategies (Fig. 5) & AD atlas / 100M scalability (Fig. 6)
bash scripts/reproduce/reproduce_fig5.sh --mode full --data-dir ./data --out-dir ./results/figures
bash scripts/reproduce/reproduce_fig6.sh --mode full --shared-dir ./in_house_data/shared_data --out-dir ./results/figures

# Step 4. All 32 Supplementary Figures (S1–S6, S11–S21, S23, S27–S33, S39–S40, R2 & Extended Figs)
bash scripts/reproduce/reproduce_supp.sh --out-dir ./results/figures
```
:::

::::

---

## Running a Targeted Subset of Datasets or Methods

You do not need to download every dataset to verify the benchmark engine. `scripts/reproduce_benchmark.py` links the exact FAISS IVF-Flat cosine retrieval engine (`retrieval/faiss_retrieval.py`) directly to the official 21-metric evaluator (`quantitative_metrics/metrics.py`) and accepts `--datasets` and `--methods` filters:

```bash
# Example: reproduce Pancreas and Arterial-RCA for four selected methods
python scripts/reproduce_benchmark.py \
  --data_dir ./data \
  --datasets Pancreas Arterial-RCA \
  --methods scimilarity scfoundation scgpt pca \
  --output_csv ./results/subset_benchmark.csv
```

To regenerate embeddings from raw `.h5ad` expression matrices for traditional baselines before running retrieval:

```bash
# Raw-count paired scVI / LDVAE / CellBlast (Python 3.11 / env2 or env6)
python model_inference/scvi/train_scvi_paired.py \
  --input_adata data/Arterial-Aortia/aorta_sc.h5ad \
  --pair_adata data/Arterial-Aortia/aorta_st.h5ad \
  --output_data data/Arterial-Aortia/embeddings/scvi/sc_embeds.npy \
  --output_pair_data data/Arterial-Aortia/embeddings/scvi/st_embeds.npy

python model_inference/linearscvi/train_linearscvi_paired.py \
  --input_adata data/Arterial-Aortia/aorta_sc.h5ad \
  --pair_adata data/Arterial-Aortia/aorta_st.h5ad \
  --output_data data/Arterial-Aortia/embeddings/linearscvi/sc_embeds.npy \
  --output_pair_data data/Arterial-Aortia/embeddings/linearscvi/st_embeds.npy

# CellFishing.jl (Julia 1.6.7 / env7) + export to standard ranked CSVs
julia model_inference/cellfishing/run_cellfishing.jl \
  data/Limb-Embryo/sc_hindlimb.h5ad \
  data/Limb-Embryo/st_hindlimb.h5ad \
  data/Limb-Embryo/cellfishing/st_sc

python model_inference/cellfishing/export_retrieval_csv.py \
  --neighbors_tsv data/Limb-Embryo/cellfishing/st_sc/neighbors_index_100.tsv \
  --ref_adata data/Limb-Embryo/sc_hindlimb.h5ad \
  --qry_adata data/Limb-Embryo/st_hindlimb.h5ad \
  --obs cell_type,donor_id \
  --output_dir data/Limb-Embryo/cellfishing/st_sc
```

---

## Numerical Parity & Automated Checks

Independent runs on Linux (`Python 3.11`, `faiss-cpu 1.16.1`, deterministic FAISS seed `1234`) confirm exact numerical parity across cross-platform (`Pancreas`), cross-technology (`Arterial-RCA`), and cross-species (`Cerebellum-dev`) benchmarks (`median |ΔAcc| = 0.0000`, `max |ΔAcc| ≤ 0.0005`).

Whenever you modify code or data paths, run the automated test suite (`tests/test_retrieval_metrics.py` + `tests/test_pipeline_integrity.py`):

```bash
python -m unittest discover -s tests -v
```

The **42 automated tests** verify exact hand-calculated nDCG@K, Normalized Entropy@K, exhaustive $\alpha$-IDCG optimality, `reference_obs.csv` pool export, Fig. 4c/4d numerical parity and `CellFishing.jl` distance polarity, bash syntax across all runner scripts, AST parsing across all Python modules, presence of all per-subpanel plotting scripts and source CSVs, and zero hardcoded machine paths.
