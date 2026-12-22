# CLI Reference

This reference documents the primary command-line interfaces for retrieval, end-to-end benchmark reproduction, `CellFishing.jl` CSV export, and adaptive novel-cell thresholding.

---

## 1. `retrieval/main.py`

Runs FAISS IVF-Flat cosine retrieval in either **single-dataset split mode** or **paired query–reference mode**, exporting `index.csv`, `distances.npy`, `reference_obs.csv`, and ranked `<obs>.csv` files.

```bash
python retrieval/main.py [OPTIONS]
```

| Argument | Required | Choices / Default | Description |
|---|---|---|---|
| `--input_adata` | Yes | 1+ `.h5ad` paths | Query `.h5ad` file(s) (or single combined `.h5ad` in split mode) |
| `--input_embeddings` | Yes | 1+ `.npy` paths | Query `.npy` embedding file(s) matching `--input_adata` row counts |
| `--method` | Yes | `str` | Method label logged during execution |
| `--retrieved_for_each_cell` | Yes | `int` | Top-$K$ nearest reference neighbors to retrieve per query cell (official: `50`) |
| `--faiss_search` | Yes | `L2`, `cosine` | Coarse quantizer type (`L2` = `IndexFlatL2` + `METRIC_INNER_PRODUCT` on L2-normalized vectors) |
| `--obs` | Yes | Comma-separated `str` | `obs` metadata columns to export (e.g., `cell_type,donor_id`; `donor_id` is saved as `batch.csv`) |
| `--output_dir` | Yes | `path` | Destination directory for ranked CSVs, `distances.npy`, and `reference_obs.csv` |
| `--query_indexes` | No | `.npy` path (`None`) | Query index array for single-dataset mode (defaults to all cells) |
| `--target_indexes` | No | `.npy` path (`None`) | Eligible reference index array (defaults to complement of `--query_indexes`) |
| `--has_paired_data` | No | flag | Enable paired query–reference mode |
| `--paired_adata` | Paired | 1+ `.h5ad` paths | Reference `.h5ad` file(s) |
| `--pair_embeddings` | Paired | 1+ `.npy` paths | Reference `.npy` embedding file(s) |
| `--norm` | No | `standard`, `sc1p`, `no` (`None`) | Optional pre-retrieval embedding transformation |

---

## 2. `scripts/reproduce_benchmark.py`

Unified, deterministic reproduction & parity driver calling `retrieval/faiss_retrieval.py` and `quantitative_metrics/metrics.py`.

```bash
python scripts/reproduce_benchmark.py \
  --data_dir ./data \
  --output_csv ./results_reproduced.csv \
  [--datasets Pancreas Arterial-RCA] \
  [--methods scfoundation scimilarity pca] \
  [--backend faiss|exact] \
  [--k 50] \
  [--verify_against reference.csv]
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--data_dir` | No | `<repo>/data` | Root directory containing dataset folders and embeddings |
| `--output_csv` | Yes | — | Output CSV path for reproduced metrics (all 21 metrics + exact random baselines) |
| `--datasets` | No | `None` (all) | Space-separated subset of datasets (`PBMC-Ding`, `Pancreas`, `Tabula-Sapiens`, `Cerebellum-dev`, `Muscle-Aging`, `Arterial-Aorta`, `Arterial-RCA`, `Limb-Embryo`) |
| `--methods` | No | `None` (all 12) | Space-separated subset of method keys or display names |
| `--backend` | No | `faiss` if installed else `exact` | `faiss` (exact manuscript `IndexIVFFlat`) or `exact` (NumPy brute-force cosine) |
| `--k` | No | `50` | Evaluation rank cutoff $K$ |
| `--verify_against` | No | `None` | Optional reference CSV; prints `max|ΔAcc|` and `median|ΔAcc|` parity check |

---

## 3. `model_inference/cellfishing/export_retrieval_csv.py`

Converts `CellFishing.jl`'s `neighbors_index_100.tsv` into standard SCRetrieval ranked CSVs and `reference_obs.csv` consumed by `quantitative_metrics/calulate_metrics_*.py`.

```bash
python model_inference/cellfishing/export_retrieval_csv.py \
  --neighbors_tsv path/to/neighbors_index_100.tsv \
  --ref_adata path/to/ref.h5ad \
  --qry_adata path/to/qry.h5ad \
  --obs cell_type,donor_id \
  --output_dir path/to/out_dir \
  [--top_k 100]
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--neighbors_tsv` | Yes | — | Path to `neighbors_index_100.tsv` produced by `run_cellfishing.jl` |
| `--ref_adata` | Yes | — | Reference `.h5ad` file (complete eligible reference pool) |
| `--qry_adata` | Yes | — | Query `.h5ad` file |
| `--obs` | Yes | — | Comma-separated `obs` columns (`donor_id` is written to `batch.csv`) |
| `--output_dir` | Yes | — | Output directory for `<col>.csv` and `reference_obs.csv` |
| `--top_k` | No | `100` | Number of retrieved neighbors to export |

---

## 4. `downstream_analysis/novel_celltype_detection/adaptive_threshold.py`

Computes the adaptive local-window similarity threshold for novel cell-state detection.

```bash
python downstream_analysis/novel_celltype_detection/adaptive_threshold.py \
  --input_csv query_scores.csv \
  --score_col top1_similarity \
  [--window_fraction 0.05] \
  [--window_size 20] \
  [--min_window 5] \
  [--output_csv predicted_novel.csv]
```

| Argument | Required | Default | Description |
|---|---|---|---|
| `--input_csv` | Yes | — | Input CSV with per-query Top-1 similarity scores |
| `--score_col` | No | `top1_similarity` | Column name containing Top-1 similarity scores |
| `--window_fraction` | No | `0.05` | Adjacent window width as a fraction of query cells in `(0, 0.5)` (e.g., `0.001` for 0.1% rare states) |
| `--window_size` | No | `None` | Explicit integer cell count per window (overrides `--window_fraction`) |
| `--min_window` | No | `5` | Minimum cells per window to suppress single-cell noise |
| `--output_csv` | No | `None` | Optional output CSV path appending `is_novel_adaptive` boolean column |
