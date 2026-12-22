# Installation

SCRetrieval separates **evaluation & retrieval** from **per-model inference** so you can reproduce metrics and retrieval results in minutes using a single lightweight Python 3.11 environment, and only install model-specific environments when regenerating embeddings from raw `.h5ad` files.

---

## 1. Clone the Repository

```bash
git clone https://github.com/fym0503/SCRetrieval.git
cd SCRetrieval
```

---

## 2. Lightweight Evaluation Environment (Recommended First Step)

The lightweight evaluation environment (`scretrieval-eval`, Python 3.11) installs `faiss-cpu`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `anndata`, `scanpy`, `h5py`, `statsmodels`, `matplotlib`, and `seaborn`. It supports:

- `retrieval/main.py` and `retrieval/faiss_retrieval.py`
- `quantitative_metrics/metrics.py` and all `calulate_metrics_*.py` drivers
- `scripts/reproduce_benchmark.py` (one-command end-to-end reproduction)
- `model_inference/cellfishing/export_retrieval_csv.py`
- `downstream_analysis/novel_celltype_detection/adaptive_threshold.py`
- `tests/` unit test suite

```bash
bash environments/env_eval_installation.sh
conda activate scretrieval-eval
```

Alternatively, install directly into an existing Python 3.11 environment:

```bash
pip install -r environments/requirements_eval.txt
```

---

## 3. Per-Model Inference Environments (`env1`–`env7`)

Foundation models and traditional methods have mutually incompatible PyTorch, CUDA, `anndata`, and `transformers` requirements. SCRetrieval provides isolated Conda/Julia installation scripts in `environments/`:

| Script | Runtime | Requirements Spec | Benchmarked Methods |
|---|---|---|---|
| `environments/env_eval_installation.sh` | Python 3.11 | `requirements_eval.txt` | Retrieval (`faiss-cpu`), Metrics, `reproduce_benchmark.py`, `tests/` |
| `environments/env1_installation.sh` | Python 3.8 | `env1_requirements.txt` | **UCE**, **SCimilarity** |
| `environments/env2_installation.sh` | Python 3.11 | `env2_requirements.txt` | **Geneformer**, **scFoundation**, **scVI**, **LDVAE**, **PCA**, `faiss-cpu` |
| `environments/env3_installation.sh` | Python 3.10 | `env3_requirements.txt` | **scGPT** |
| `environments/env4_installation.sh` | Python 3.10 | `env4_requirements.txt` | **scMuLan** |
| `environments/env5_installation.sh` | Python 3.9 | `env5_requirements.txt` | **CellPLM** |
| `environments/env6_installation.sh` | Python 3.9.19 | `env6_requirements.txt` | **CellBlast** |
| `environments/env7_installation.sh` | Julia 1.6.7 | `Pkg.add(["HDF5", "CellFishing"])` | **CellFishing.jl** |

Every `.sh` installer uses `set -euo pipefail`, initializes Conda cleanly via `eval "$(conda shell.bash hook)"`, and can be executed from the repository root:

```bash
# Example: install Python 3.11 core inference + FAISS environment
bash environments/env2_installation.sh
```

---

## 4. Julia 1.6.7 + `CellFishing.jl` Setup

`CellFishing.jl` requires **Julia 1.6.7** along with the `HDF5` and `CellFishing` packages. Running `env7_installation.sh` downloads Julia 1.6.7 (Linux x86\_64), extracts it if not already present, and installs both Julia packages cleanly:

```bash
bash environments/env7_installation.sh
```

To verify your Julia installation manually:

```bash
julia -e 'using HDF5, SparseArrays, CellFishing; println("CellFishing.jl ready")'
```

---

## 5. Troubleshooting

:::{admonition} CUDA PyTorch Wheel Compatibility
:class: tip
`env2_installation.sh` and `env3_installation.sh` default to CUDA 11.8 PyTorch wheels (`--index-url https://download.pytorch.org/whl/cu118`). On newer CUDA 12.x GPUs (e.g., RTX 4090 / 5090, H100) or CPU-only machines (including Apple Silicon macOS), install the appropriate `torch` wheel first and then install the remaining packages.
:::

:::{admonition} Installing Geneformer from Hugging Face without Large LFS Blobs
:class: note
Cloning `ctheodoris/Geneformer` normally downloads multi-gigabyte LFS model checkpoints automatically. To install only the Python package code into `env2`:
```bash
GIT_LFS_SKIP_SMUDGE=1 pip install --no-deps git+https://huggingface.co/ctheodoris/Geneformer.git
```
Download specific model checkpoints (e.g., `gf-12L-30M-i2048`) separately into `$SCRET_MODELS_DIR/gf_v1_12L_30M`.
:::

:::{admonition} Running without FAISS (`--backend exact`)
:class: note
If `faiss-cpu` is unavailable on a given platform, `scripts/reproduce_benchmark.py` supports `--backend exact` (exact brute-force L2-normalized inner product in NumPy). Note that exact manuscript parity (`max |ΔAcc| ≤ 0.0005`) uses `--backend faiss` (`IndexIVFFlat`, `nlist=32`, `nprobe=4`).
:::
