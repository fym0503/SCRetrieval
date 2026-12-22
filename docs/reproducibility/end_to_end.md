# End-to-End Benchmark Reproduction & Parity Verification

SCRetrieval provides a single deterministic entrypoint, [`scripts/reproduce_benchmark.py`](https://github.com/fym0503/SCRetrieval/blob/main/scripts/reproduce_benchmark.py), that links the exact manuscript FAISS IVF-Flat retrieval engine (`retrieval/faiss_retrieval.py`) directly to the official 21-metric engine (`quantitative_metrics/metrics.py`).

---

## 1. Step-by-Step Reproduction

### A. Install & Verify Environment

```bash
bash environments/env_eval_installation.sh
conda activate scretrieval-eval

# Verify all 32 metric & pipeline integrity tests pass
python -m unittest discover -s tests -v
```

### B. Download Datasets & Precomputed Embeddings

Download the dataset and embedding archives from the [SCRetrieval Google Drive](https://drive.google.com/drive/folders/1BpVqwQc2uCDatsNCr-QTUDxt2oWbRt43?usp=sharing) and unpack them under `data/` following [Datasets & Data Organization](../benchmark/datasets.md).

### C. Run Unified Benchmark Reproduction

```bash
# Full reproduction across all available datasets & methods
python scripts/reproduce_benchmark.py \
  --data_dir ./data \
  --output_csv ./reproduced_benchmark.csv

# Targeted parity check on Pancreas, Arterial-RCA, and Cerebellum-dev
python scripts/reproduce_benchmark.py \
  --data_dir ./data \
  --datasets Pancreas Arterial-RCA Cerebellum-dev \
  --output_csv ./parity_check.csv
```

### D. Regenerating the 16 Round 2 Post-Fix Traditional-Method Pairs

For all 16 traditional-method pairs affected by preprocessing bugs during Round 2 (Major Comment #2), regenerate the patched embeddings / LSH neighbor files from the raw `.h5ad` datasets:

| Method | Datasets Regenerated (16 Pairs Total) | Patched Script |
|---|---|---|
| **CellFishing.jl** (5) | `Cerebellum-dev`, `Muscle-Aging`, `Limb-Embryo`, `Arterial-Aorta`, `Arterial-RCA` | `model_inference/cellfishing/run_cellfishing.jl` + `export_retrieval_csv.py` |
| **scVI** (5) | `Cerebellum-dev`, `Muscle-Aging`, `Limb-Embryo`, `Arterial-Aorta`, `Arterial-RCA` | `model_inference/scvi/train_scvi_paired.py` |
| **LDVAE** (5) | `Cerebellum-dev`, `Muscle-Aging`, `Limb-Embryo`, `Arterial-Aorta`, `Arterial-RCA` | `model_inference/linearscvi/train_linearscvi_paired.py` |
| **CellBlast** (1) | `Muscle-Aging` | `model_inference/cellblast/embeddings_paired.py` |

Then evaluate all 16 post-fix runs with exact official metrics via `scripts/reproduce_benchmark.py` (or `r2_benchmarks/run_cpu_fixes_major2_ad.py`).

---

## 2. Verified FAISS IVF-Flat Parity Table

Independent end-to-end verification on a clean Linux server (`Python 3.11`, `faiss-cpu 1.16.1`, deterministic default FAISS seed `1234`) confirms exact numerical parity on unchanged R1/R2 pairs:

| Dataset | Verified Methods | Median $|\Delta\text{Acc}|$ | Max $|\Delta\text{Acc}|$ | Status |
|---|---|---:|---:|---|
| **Pancreas** (4 LOPO splits) | 11 methods (7 FMs + 4 TMs) | `0.0000` | `0.0001` | Exact parity |
| **Arterial-RCA** (Slide-seq → scRNA) | 11 methods (7 FMs + 4 TMs) | `0.0000` | `0.0001` | Exact parity |
| **Cerebellum-dev** (Mouse → Human) | 3 verified unchanged pairs | `0.0000` | `0.0005` | Exact parity |

### Edge-Case Audit Notes

- **`Limb-Embryo` × `scVI` / `LDVAE` (raw counts)**: Because `sc_hindlimb.h5ad` stored log-normalized floats in `.X` and raw integer counts in `.raw.X`, both pairs were affected by the count-scaling bug and are included among the 16 updated post-fix runs (`scVI: 0.4988 → 0.5198`, `LDVAE: 0.4095 → 0.3466`).
- **`Arterial-RCA` × `CellBlast` (raw counts)**: Retraining on raw counts still yields `AvgAcc@50 = 0.1791` vs. `Random Baseline = 0.1860` (`88.6%` lymphocyte majority-vote collapse), confirming a genuine Slide-seq sparsity limitation rather than a preprocessing bug; R1 values are retained unchanged.

---

## 3. Automated Test Suite (`tests/`)

Run the complete test suite at any time:

```bash
python -m unittest discover -s tests -v
```

| Test Module | Tests | What It Verifies |
|---|---:|---|
| `tests/test_retrieval_metrics.py` | 26 | Exact hand-calculated nDCG@K, Normalized Entropy@K, exhaustive small-pool $\alpha$-IDCG optimality, non-consumption of novelty by wrong cells, `NaN` exclusion when $R_i=0$, strict `alpha`/`k`/reference validation, driver kwargs, and `reference_obs.csv` export |
| `tests/test_pipeline_integrity.py` | 6 | `bash -n` syntax + `set -euo pipefail` + Unix LF across all `scripts/*.sh` & `environments/*.sh`, no duplicate `scimilarity` or wrong `scMulan` casing, `ast.parse` across all `model_inference/` and `r2_benchmarks/` scripts, zero hardcoded personal paths across the codebase, and synthetic end-to-end exact check of `reproduce_benchmark.py` |
