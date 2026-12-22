# SCRetrieval Environments

## 1. Clone the Repository

```bash
git clone https://github.com/fym0503/SCRetrieval.git
cd SCRetrieval
```

## 2. Lightweight Evaluation Environment (Recommended First Step)

If you are using the precomputed embeddings from `data/` to run retrieval (`retrieval/`), evaluate all 21 official metrics (`quantitative_metrics/`), run one-command reproduction (`scripts/reproduce_benchmark.py`), export `CellFishing.jl` TSV outputs, or execute the test suite (`tests/`), you **do not** need all 7 model environments. Install the single lightweight Python 3.11 evaluation environment instead:

```bash
bash environments/env_eval_installation.sh
conda activate scretrieval-eval
```

Or install directly into an existing Python 3.11 environment:

```bash
pip install -r environments/requirements_eval.txt
```

## 3. Per-Method Model Inference Environments

Each foundation model or traditional method in `model_inference/` has its own pinned Python or Julia environment to avoid dependency conflicts across upstream frameworks:

| Installation Script | Python / Julia Version | Requirements File | Methods Supported |
|---|---|---|---|
| `env_eval_installation.sh` | Python 3.11 | `requirements_eval.txt` | Retrieval (`faiss-cpu`), Metrics, `reproduce_benchmark.py`, `tests/` |
| `env1_installation.sh` | Python 3.8 | `env1_requirements.txt` | UCE, SCimilarity |
| `env2_installation.sh` | Python 3.11 | `env2_requirements.txt` | Geneformer, scFoundation, scVI, PCA, LDVAE, FAISS evaluation |
| `env3_installation.sh` | Python 3.10 | `env3_requirements.txt` | scGPT |
| `env4_installation.sh` | Python 3.10 | `env4_requirements.txt` | scMuLan |
| `env5_installation.sh` | Python 3.9 | `env5_requirements.txt` | CellPLM |
| `env6_installation.sh` | Python 3.9.19 | `env6_requirements.txt` | CellBlast |
| `env7_installation.sh` | Julia 1.6.7 | *(installs `HDF5` & `CellFishing` via `Pkg`)* | CellFishing.jl |

### Setup Instructions

All installation scripts initialize conda via `eval "$(conda shell.bash hook)"` and can be invoked from the repository root or from `environments/`:

```bash
# Example: install the core Python 3.11 inference + FAISS environment
bash environments/env2_installation.sh

# Example: install Julia 1.6.7 + HDF5 + CellFishing.jl
bash environments/env7_installation.sh
```

> **Note on CUDA wheels:** `env2_installation.sh` and `env3_installation.sh` install PyTorch CUDA 11.8 wheels by default. On CPU-only or newer CUDA hosts, install the matching PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) before installing the remaining packages.
